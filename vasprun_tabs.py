"""Additional analysis tabs built from a single vasprun.xml file.

The file is parsed once (and cached) by ``load_vasprun``. ``available_tabs`` then says which
tabs make sense for this calculation, and each ``render_*`` function draws one tab.
"""
import os
import re
import tempfile
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from incar_parameters import get_parameter_explanation

# Fixed categorical order (colour-blind validated); a colour always belongs to the same entity.
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
DASHES = ['solid', 'dash', 'dot', 'dashdot']

KB_EV = 8.617333262e-5  # eV/K
HBAR_C = 1.973269804e-5  # eV*cm
AMU_A3_TO_G_CM3 = 1.66053906660
VASP_TO_THZ = 15.633302  # sqrt(eV/A^2/amu) -> THz
THZ_TO_CM1 = 33.35640952
THZ_TO_MEV = 4.135667696
KBAR_TO_GPA = 0.1


# ---------------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------------
class VasprunData:
    """Parsed Vasprun plus the few items pymatgen does not expose. Treat as read-only."""

    def __init__(self, vasprun, content, partial):
        self.run = vasprun
        self.partial = partial
        self.notice = ''
        self.params = vasprun.parameters
        self.incar = vasprun.incar
        self.steps = vasprun.ionic_steps
        self.species = _parse_atomtypes(content)
        self.symbols = list(vasprun.atomic_symbols)
        self.step_times = _parse_times(content)
        self.born_charges = _parse_born_charges(content)
        self.hessian_in_thz2 = bool(
            re.search(r'<dynmat>.*?<i[^>]*name="unit"[^>]*>\s*THz\^2', content, re.S))

        self.structures = [s['structure'] for s in self.steps if s.get('structure') is not None]
        self.initial_structure = vasprun.initial_structure
        # An interrupted run has no "finalpos" block, so use the last completed step instead.
        if partial and self.structures:
            self.final_structure = self.structures[-1]
        else:
            self.final_structure = vasprun.final_structure

    @property
    def noncollinear(self):
        return bool(self.params.get('LNONCOLLINEAR', False) or self.params.get('LSORBIT', False))

    @property
    def spin_polarized(self):
        return self.params.get('ISPIN', 1) == 2 and not self.noncollinear

    @property
    def is_md(self):
        return self.params.get('IBRION', -1) == 0 and self.params.get('NSW', 0) > 0

    @property
    def md_frames(self):
        """MD frames as dicts with 'energy' and 'structure' (machine-learned runs store them apart)."""
        if self.run.md_data:
            return [f for f in self.run.md_data if 'energy' in f]
        return [{'energy': s, 'structure': s.get('structure')} for s in self.steps if 'kinetic' in s]


def _to_float(text):
    try:
        return float(text)
    except ValueError:  # VASP prints **** when a number overflows its field
        return float('nan')


def _parse_atomtypes(content):
    match = re.search(r'<array name="atomtypes"\s*>(.*?)</array>', content, re.S)
    rows = []
    if match:
        for rc in re.findall(r'<rc>(.*?)</rc>', match.group(1), re.S):
            cells = [c.strip() for c in re.findall(r'<c>(.*?)</c>', rc, re.S)]
            if len(cells) >= 5:
                rows.append({
                    'Element': cells[1],
                    'Atoms': int(cells[0]),
                    'Mass (amu)': _to_float(cells[2]),
                    'Valence electrons': _to_float(cells[3]),
                    'Pseudopotential': cells[4],
                })
    return rows


def _parse_times(content):
    """Wall time (s) of every ionic step."""
    times = []
    for text in re.findall(r'<time name="totalsc"\s*>(.*?)</time>', content):
        numbers = re.findall(r'\d+\.\d{2}', text)  # neighbouring columns can touch each other
        times.append(float(numbers[-1]) if numbers else float('nan'))
    return times


def _parse_born_charges(content):
    blocks = re.findall(r'<array name="born_charges"\s*>(.*?)</array>', content, re.S)
    if not blocks:
        return None
    rows = [[_to_float(x) for x in v.split()] for v in re.findall(r'<v>(.*?)</v>', blocks[-1], re.S)]
    if not rows or len(rows) % 3 or any(len(r) != 3 for r in rows):
        return None
    return np.array(rows).reshape(-1, 3, 3)


@st.cache_resource(max_entries=4, ttl=3600, show_spinner="Reading vasprun.xml...")
def load_vasprun(content):
    from pymatgen.io.vasp.outputs import Vasprun

    def _parse(text, strict):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False, encoding='utf-8') as f:
            f.write(text)
            path = f.name
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                return Vasprun(path, parse_dos=True, parse_eigen=True, parse_potcar_file=False,
                               exception_on_bad_xml=strict)
        finally:
            os.unlink(path)

    try:
        return VasprunData(_parse(content, True), content, False)
    except Exception as e:
        error = e

    # Interrupted calculation: keep everything up to the last completed ionic step.
    marker = '</calculation>'
    end = content.rfind(marker)
    if end != -1:
        try:
            repaired = content[:end + len(marker)] + '\n</modeling>\n'
            data = VasprunData(_parse(repaired, True), repaired, True)
            data.notice = partial_notice(content)
            return data
        except Exception:
            pass
    try:
        data = VasprunData(_parse(content, False), content, True)
        data.notice = partial_notice(content)
        return data
    except Exception:
        raise ValueError(f"vasprun.xml could not be read: {error}")


# ---------------------------------------------------------------------------------------------
# Explaining missing data
# ---------------------------------------------------------------------------------------------
# What a tab needs: (name used in messages, text that marks its presence, when VASP writes it)
REQUIREMENTS = {
    'dos': ('density of states', '<dos', "VASP writes the density of states only at the end of the run."),
    'bands': ('band energies (eigenvalues)', '<eigenvalues>',
              "VASP writes the band energies only at the end of the run."),
    'ionic': ('ionic steps with energies', '</calculation>',
              "This tab needs at least one completed ionic step."),
    'any': ('results', '</calculation>', "Results appear after the first completed ionic step."),
}


def is_finished(content):
    """VASP closes the root element only when it ends normally."""
    return content.rstrip().endswith('</modeling>')


def describe_progress(content):
    """One sentence on how far an unfinished run got."""
    done = content.count('</calculation>')
    running = content[content.rfind('</calculation>') + 1:].count('</scstep>')
    nsw = re.search(r'name="NSW"\s*>\s*(\d+)', content)
    limit = f" (NSW = {nsw.group(1)})" if nsw and int(nsw.group(1)) > 1 else ''
    text = f"The file contains {done} completed ionic step{'' if done == 1 else 's'}{limit}"
    if running:
        text += f" and {running} electronic step{'' if running == 1 else 's'} of the next one"
    return text + "."


def partial_notice(content):
    """Message for a file of which only a part could be used."""
    if is_finished(content):
        return ("⚠️ **A part of this file is damaged and could not be read**, although the calculation finished. "
                "Try copying vasprun.xml again. Only the readable data are shown.")
    return ("⏳ **The VASP calculation has probably not finished yet**, or it was stopped before the end. "
            f"{describe_progress(content)} Only the data written so far are shown.")


def explain_problem(content, kind, error=None):
    """(level, message) saying why ``kind`` cannot be shown; level is 'info', 'warning' or 'error'."""
    name, marker, timing = REQUIREMENTS[kind]
    if '<modeling' not in content:
        return 'error', ("**This does not look like a vasprun.xml file.** It is empty or has different content. "
                         "Please check that you uploaded the right file.")
    if not is_finished(content):
        return 'warning', ("⏳ **The VASP calculation has probably not finished yet**, or it was stopped before the end "
                           f"(for example by a time limit or a crash).\n\n{describe_progress(content)} {timing}\n\n"
                           "Upload vasprun.xml again after the calculation has finished. If it is no longer running, "
                           "check the end of OUTCAR and the job output for the reason.")
    if marker not in content or (kind == 'ionic' and isinstance(error, (KeyError, IndexError))) \
            or (kind == 'ionic' and "'e_0_energy'" in str(error)):
        if kind == 'any':
            return 'warning', ("⚠️ **The calculation ended, but vasprun.xml contains no ionic steps or results.** "
                               "Please check OUTCAR and the job output.")
        algo = re.search(r'<incar>.*?name="ALGO"[^>]*>\s*([^<]*?)\s*<.*?</incar>', content, re.S)
        reason = f" (ALGO = {algo.group(1)})" if algo else ''
        return 'info', (f"ℹ️ **The calculation finished, but this file contains no {name}.** This is normal for some "
                        f"types of calculation{reason}, such as GW, BSE or other response-function runs, and "
                        "machine-learned molecular dynamics. The other tabs show what is available.")
    return 'error', (f"**The {name} could not be read, although the calculation finished.** The file may be damaged, "
                     "for example by an incomplete copy, or use a format that is not supported.")


def show_problem(content, kind, error=None):
    level, message = explain_problem(content, kind, error)
    {'info': st.info, 'warning': st.warning, 'error': st.error}[level](message)
    if level == 'error' and error is not None:
        with st.expander("Technical details"):
            st.code(f"{type(error).__name__}: {error}", language=None)


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------
def _style(fig, title, xlabel, ylabel, height=480, legend=True, **layout):
    axis = dict(title_font=dict(size=18, color='#191919'), tickfont=dict(size=15, color='#444444'),
                gridcolor='#e7e7e7', zeroline=False, linecolor='#c2c2c2', showline=True, automargin=True)
    fig.update_layout(
        title=dict(text=title, font=dict(size=21, color='#191919')),
        xaxis=dict(title=dict(text=xlabel, standoff=12), **axis),
        yaxis=dict(title=dict(text=ylabel, standoff=12), **axis),
        height=height, plot_bgcolor='white', paper_bgcolor='white',
        font=dict(size=15, color='#191919'),
        hoverlabel=dict(font=dict(size=14)),
        showlegend=legend,
        legend=dict(orientation='h', y=1.0, yanchor='bottom', x=1, xanchor='right',
                    font=dict(size=14, color='#191919')),
        margin=dict(t=90, b=60, l=70, r=30),
    )
    if xlabel in ('SCF step', 'Ionic step', 'Atom index', 'Mode'):
        values = np.concatenate([np.asarray(t.x, dtype=float) for t in fig.data if t.x is not None])
        if len(values) and np.ptp(values) < 10:  # few points: avoid ticks such as 1.5
            fig.update_xaxes(dtick=1)
    fig.update_layout(**layout)
    return fig


def _show(fig, key):
    st.plotly_chart(fig, width='stretch', theme=None, key=key)


def _line(x, y, name, index=0, markers=False, **kwargs):
    return go.Scatter(
        x=x, y=y, name=name, mode='lines+markers' if markers else 'lines',
        line=dict(width=2, color=COLORS[index % len(COLORS)], dash=DASHES[index // len(COLORS) % len(DASHES)]),
        marker=dict(size=8), **kwargs)


def _csv_button(df, label, filename, key):
    st.download_button(label, df.to_csv(index=False), file_name=filename, mime='text/csv',
                       type='primary', key=key)


def _pick_step(data, key, label="Ionic step"):
    n = len(data.steps)
    if n <= 1:
        return 0
    return st.slider(label, 1, n, n, key=key) - 1


def _free_mask(structure):
    """Boolean (N, 3) array, False where selective dynamics fixes a coordinate."""
    sd = structure.site_properties.get('selective_dynamics') if structure is not None else None
    if sd is None or any(row is None for row in sd):
        return None
    return np.array(sd, dtype=bool)


def _step_forces(step):
    """Forces of a step with fixed coordinates set to zero, plus the free-coordinate mask."""
    forces = np.asarray(step['forces'], dtype=float)
    mask = _free_mask(step.get('structure'))
    if mask is not None and mask.shape == forces.shape:
        return np.where(mask, forces, 0.0), mask
    return forces, None


def _response_algo(data):
    """ALGO tag when this is a many-body/response run (GW, BSE, CHI, ...), otherwise None."""
    algo = str(data.incar.get('ALGO', '')).strip()
    known = ('GW', 'EVGW', 'QPGW', 'SCGW', 'G0W0', 'BSE', 'TDHF', 'TIMEEV', 'CHI', 'ACFDT', 'RPA')
    return algo.upper() if algo.upper().startswith(known) else None


def _functional(data):
    if _response_algo(data):
        return '-'  # the tags describe the many-body step, not the functional of the orbitals
    try:
        return data.run.run_type.replace('PBEO', 'PBE0')
    except Exception:
        return 'Unknown'


def _calculation_type(data):
    ibrion = data.params.get('IBRION', -1)
    if _response_algo(data):
        return f'Many-body ({_response_algo(data)})'
    if data.run.dielectric_data and not data.steps:
        return 'Response function'
    if data.is_md:
        return 'Molecular dynamics'
    if ibrion in (5, 6):
        return 'Phonons (FD)'
    if ibrion in (7, 8):
        return 'Phonons (DFPT)'
    if ibrion in (1, 2, 3) and data.params.get('NSW', 0) > 0:
        return 'Relaxation'
    return 'Single point'


def band_edges(data):
    """Band edges from occupations. Returns None when eigenvalues are missing."""
    from pymatgen.electronic_structure.core import Spin
    eig = data.run.eigenvalues
    if not eig:
        return None
    result = {'channels': [], 'metal': False}
    for spin, values in eig.items():
        energies, occ = values[..., 0], values[..., 1]
        filled = occ > 0.5
        n_filled = filled.sum(axis=1)
        channel = {
            'spin': 'Up' if spin == Spin.up else 'Down',
            # A band filled at some k-points only, or a partly filled state, means a metal.
            'metal': bool(np.ptp(n_filled) > 0 or ((occ > 0.05) & (occ < 0.95)).any()),
            'vbm': -np.inf, 'cbm': np.inf, 'vbm_k': None, 'cbm_k': None, 'direct': None,
        }
        top = np.where(filled, energies, -np.inf).max(axis=1)
        bottom = np.where(filled, np.inf, energies).min(axis=1)
        if np.isfinite(top).any():
            channel['vbm_k'] = int(np.argmax(top))
            channel['vbm'] = float(top.max())
        if np.isfinite(bottom).any():
            channel['cbm_k'] = int(np.argmin(bottom))
            channel['cbm'] = float(bottom.min())
        gaps = bottom - top
        if np.isfinite(gaps).any():
            channel['direct'] = float(np.min(gaps[np.isfinite(gaps)]))
        if channel['cbm'] <= channel['vbm']:
            channel['metal'] = True
        result['channels'].append(channel)
    vbm_channel = max(result['channels'], key=lambda c: c['vbm'])
    cbm_channel = min(result['channels'], key=lambda c: c['cbm'])
    result['vbm'], result['cbm'] = vbm_channel['vbm'], cbm_channel['cbm']
    result['vbm_k'], result['cbm_k'] = vbm_channel['vbm_k'], cbm_channel['cbm_k']
    result['metal'] = any(c['metal'] for c in result['channels']) or result['cbm'] <= result['vbm']
    result['known'] = bool(np.isfinite(result['vbm']) and np.isfinite(result['cbm']))
    result['gap'] = 0.0 if result['metal'] else result['cbm'] - result['vbm']
    return result


def total_moment(data):
    """Total collinear moment (mu_B) from the k-weighted occupations."""
    from pymatgen.electronic_structure.core import Spin
    eig = data.run.eigenvalues
    if not data.spin_polarized or not eig or Spin.down not in eig:
        return None
    weights = np.asarray(data.run.actual_kpoints_weights, dtype=float)
    if len(weights) != eig[Spin.up].shape[0] or weights.sum() == 0:
        return None
    weights = weights / weights.sum()
    diff = eig[Spin.up][..., 1].sum(axis=1) - eig[Spin.down][..., 1].sum(axis=1)
    return float(weights @ diff)


# ---------------------------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------------------------
def render_overview(data):
    st.header("Calculation Overview")
    run, params, structure = data.run, data.params, data.final_structure

    if data.partial:
        st.warning(data.notice)

    edges = band_edges(data)
    has_energy = bool(data.steps) and 'e_0_energy' in data.steps[-1]

    row = st.columns(4)
    row[0].metric("Formula", structure.composition.reduced_formula)
    row[1].metric("Atoms", len(structure))
    row[2].metric("Calculation", _calculation_type(data))
    row[3].metric("Functional", _functional(data))

    row = st.columns(4)
    if has_energy:
        energy = float(run.final_energy)
        row[0].metric("Final energy E₀", f"{energy:.6f} eV", help="Energy extrapolated to σ → 0")
        row[1].metric("Energy per atom", f"{energy / len(structure):.6f} eV")
    if run.efermi is not None:
        row[2].metric("Fermi energy", f"{run.efermi:.4f} eV")
    if edges and edges['known']:
        row[3].metric("Band gap", "Metallic" if edges['metal'] else f"{edges['gap']:.4f} eV",
                      help="From the occupations on the k-points in this file")

    st.subheader("Convergence")
    if not has_energy:
        st.info("No total energies in this file (response-function type of calculation).")
    else:
        messages = []
        try:
            electronic = bool(run.converged_electronic)
            messages.append((electronic, "Electronic: last SCF cycle converged before NELM" if electronic else
                             "Electronic: last SCF cycle used all NELM steps and may not be converged"))
        except Exception:
            messages.append((None, "Electronic: convergence could not be determined"))
        nsw = params.get('NSW', 0)
        if data.partial:
            messages.append((None, f"Ionic: {len(data.steps)} completed step(s) in the file so far"))
        elif data.is_md:
            messages.append((None, f"Molecular dynamics: {run.md_n_steps} of {nsw} steps"))
        elif nsw > 1 and params.get('IBRION', -1) in (1, 2, 3):
            if run.converged_ionic:
                messages.append((True, f"Ionic: relaxation finished in {len(data.steps)} steps (NSW = {nsw})"))
            else:
                messages.append((False, f"Ionic: stopped at the NSW limit ({nsw} steps)"))
        for column, (ok, text) in zip(st.columns(len(messages)), messages):
            with column:
                {True: st.success, False: st.warning, None: st.info}[ok](text)

    left, right = st.columns(2)
    with left:
        st.subheader("Key settings")
        generator = run.generator
        kpts = run.kpoints
        mesh = 'Explicit list'
        if len(kpts.kpts) == 1 and kpts.num_kpts == 0:
            mesh = f"{' × '.join(str(int(k)) for k in kpts.kpts[0])} ({kpts.style.name})"
        isif = data.params.get('ISIF', 2)
        relaxed = {2: 'ions', 3: 'ions + cell', 4: 'ions + cell shape', 5: 'cell shape', 6: 'cell',
                   7: 'cell volume', 8: 'ions + volume'}.get(isif, 'ions')
        settings = [
            ("VASP version", f"{run.vasp_version}".strip()),
            ("Date", f"{generator.get('date', '')} {generator.get('time', '')}".strip()),
            ("ENCUT", f"{params.get('ENMAX', params.get('ENCUT', '-'))} eV"),
            ("k-point mesh", mesh),
            ("Irreducible k-points", len(run.actual_kpoints)),
            ("Bands (NBANDS)", params.get('NBANDS', '-')),
            ("Electrons (NELECT)", params.get('NELECT', '-')),
            ("Smearing", f"ISMEAR = {params.get('ISMEAR', '-')}, SIGMA = {params.get('SIGMA', '-')} eV"),
            ("Spin", "Non-collinear / SOC" if data.noncollinear else
             ("Polarized (ISPIN = 2)" if data.spin_polarized else "Not polarized")),
            ("Hubbard U", ", ".join(f"{el}: {u}" for el, u in run.hubbards.items())
             if run.is_hubbard else "No"),
        ]
        if _calculation_type(data) == 'Relaxation':
            settings.append(("Relaxed degrees of freedom", f"{relaxed} (ISIF = {isif})"))
        moment = total_moment(data)
        if moment is not None:
            settings.append(("Total magnetic moment", f"{moment:.4f} μB"))
        wall = np.nansum(data.step_times) if data.step_times else 0
        if wall > 0:
            settings.append(("Wall time in SCF cycles", _format_time(wall)))
        st.dataframe(pd.DataFrame([(k, str(v)) for k, v in settings], columns=['Setting', 'Value']),
                     hide_index=True, width='stretch', height='content')
    with right:
        st.subheader("Species and pseudopotentials")
        st.dataframe(pd.DataFrame(data.species), hide_index=True, width='stretch')
        lattice = structure.lattice
        st.subheader("Final cell")
        st.dataframe(pd.DataFrame({
            'a (Å)': [lattice.a], 'b (Å)': [lattice.b], 'c (Å)': [lattice.c],
            'α (°)': [lattice.alpha], 'β (°)': [lattice.beta], 'γ (°)': [lattice.gamma],
            'Volume (Å³)': [lattice.volume],
        }).round(4), hide_index=True, width='stretch')


def _format_time(seconds):
    hours, rest = divmod(int(round(seconds)), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours} h {minutes} min {secs} s" if hours else (f"{minutes} min {secs} s" if minutes else f"{seconds:.1f} s")


# ---------------------------------------------------------------------------------------------
# Input parameters
# ---------------------------------------------------------------------------------------------
def _format_value(value):
    if isinstance(value, bool):
        return '.TRUE.' if value else '.FALSE.'
    if isinstance(value, (list, tuple, np.ndarray)):
        return ' '.join(_format_value(v) for v in value)
    return str(value)


def render_parameters(data):
    st.header("Input Parameters Stored in vasprun.xml")
    st.caption("INCAR tags are those set by the user. The full list also contains every default VASP used.")

    incar_rows = []
    for name, value in data.incar.items():
        try:
            description = get_parameter_explanation(name, _format_value(value))['description']
        except Exception:
            description = ''
        incar_rows.append({'Parameter': name, 'Value': _format_value(value), 'Description': description})

    st.subheader(f"INCAR ({len(incar_rows)} tags)")
    if incar_rows:
        st.dataframe(pd.DataFrame(incar_rows), hide_index=True, width='stretch')
        st.download_button("Download INCAR", "".join(f"{r['Parameter']} = {r['Value']}\n" for r in incar_rows),
                           file_name="INCAR", type='primary', key='vt_incar_dl')
    else:
        st.info("No INCAR tags are stored in this file.")

    st.subheader("All parameters")
    query = st.text_input("Search by name", key='vt_param_search', placeholder="e.g. ENCUT, LDAU, MIX")
    rows = [{'Parameter': k, 'Value': _format_value(v), 'Set in INCAR': k in data.incar}
            for k, v in sorted(data.params.items()) if query.strip().upper() in k.upper()]
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width='stretch', height=400)
        _csv_button(df, "Download Parameters (CSV)", "vasp_parameters.csv", 'vt_param_dl')
    else:
        st.info(f"No parameter name contains '{query}'.")


# ---------------------------------------------------------------------------------------------
# Electronic convergence
# ---------------------------------------------------------------------------------------------
ENERGY_TERMS = {
    'alphaZ': 'α Z (pseudopotential core)', 'ewald': 'Ewald (ion-ion)', 'hartreedc': '-1/2 Hartree',
    'XCdc': 'XC double counting', 'pawpsdc': 'PAW double counting (pseudo)',
    'pawaedc': 'PAW double counting (all-electron)', 'eentropy': 'Entropy T·S',
    'bandstr': 'Band structure (eigenvalues)', 'atom': 'Atomic reference', 'e_fr_energy': 'Free energy F',
    'e_wo_entrp': 'Energy without entropy', 'e_0_energy': 'Energy σ → 0',
}


def render_scf(data):
    st.header("Electronic (SCF) Convergence")
    counts = [len(s['electronic_steps']) for s in data.steps]
    nelm, ediff = data.params.get('NELM'), data.params.get('EDIFF')

    row = st.columns(4)
    row[0].metric("Ionic steps", len(counts))
    row[1].metric("Total SCF steps", sum(counts))
    row[2].metric("Longest cycle", f"{max(counts)} steps", help=f"NELM = {nelm}")
    row[3].metric("EDIFF", f"{ediff:.1e} eV" if ediff else "-")
    if nelm and nelm > 1:
        full = [i + 1 for i, c in enumerate(counts) if c >= nelm]
        if full:
            shown = ', '.join(map(str, full[:15])) + (' ...' if len(full) > 15 else '')
            st.warning(f"⚠️ SCF cycle reached NELM = {nelm} in ionic step(s): {shown}")

    index = _pick_step(data, 'vt_scf_step')
    scf = [s for s in data.steps[index]['electronic_steps'] if 'e_fr_energy' in s]
    if scf:
        energies = np.array([s['e_fr_energy'] for s in scf], dtype=float)
        delta = np.abs(np.diff(energies))
        steps = np.arange(1, len(energies) + 1)
        left, right = st.columns(2)
        with left:
            fig = go.Figure(_line(steps, energies, 'Free energy', 0, markers=True,
                                  hovertemplate='SCF step %{x}<br>%{y:.8f} eV<extra></extra>'))
            _show(_style(fig, f"Free energy, ionic step {index + 1}", "SCF step", "Free energy (eV)",
                         legend=False), 'vt_scf_energy')
        with right:
            fig = go.Figure(_line(steps[1:], np.where(delta > 0, delta, np.nan), '|ΔE|', 0, markers=True,
                                  hovertemplate='SCF step %{x}<br>%{y:.2e} eV<extra></extra>'))
            if ediff:
                fig.add_hline(y=ediff, line=dict(dash='dash', color='#666666', width=1.5),
                              annotation_text="EDIFF", annotation_position="top left")
                fig.layout.annotations[-1].y = np.log10(ediff)  # annotations use log10 units on a log axis
            _style(fig, f"Energy change, ionic step {index + 1}", "SCF step", "|ΔE| (eV)", legend=False)
            fig.update_yaxes(type='log', exponentformat='power')
            positive = delta[delta > 0]
            if len(positive) and positive.max() / positive.min() > 100:
                fig.update_yaxes(dtick=1)  # label whole decades only
            _show(fig, 'vt_scf_delta')
        st.caption("Besides the total energy change, VASP also requires the band-structure energy change to drop "
                   "below EDIFF, and it runs at least NELMIN steps.")

        terms = next((s for s in reversed(scf) if 'ewald' in s), None)
        if terms:
            with st.expander("Energy contributions"):
                st.dataframe(pd.DataFrame(
                    [{'Contribution': ENERGY_TERMS.get(k, k), 'Energy (eV)': f"{v:.6f}"} for k, v in terms.items()]),
                    hide_index=True, width='stretch', height='content')
    else:
        st.info("No SCF energies are stored for this ionic step.")

    if len(counts) > 1:
        x = np.arange(1, len(counts) + 1)
        has_times = len(data.step_times) == len(counts) and np.nansum(data.step_times) > 0
        columns = st.columns(2) if has_times else [st.container()]
        with columns[0]:
            fig = go.Figure(go.Bar(x=x, y=counts, marker=dict(color=COLORS[0]),
                                   hovertemplate='Ionic step %{x}<br>%{y} SCF steps<extra></extra>'))
            _show(_style(fig, "SCF steps per ionic step", "Ionic step", "SCF steps", 400, legend=False),
                  'vt_scf_counts')
        if has_times:
            with columns[1]:
                fig = go.Figure(go.Bar(x=x, y=data.step_times, marker=dict(color=COLORS[0]),
                                       hovertemplate='Ionic step %{x}<br>%{y:.1f} s<extra></extra>'))
                _show(_style(fig, "Wall time per ionic step", "Ionic step", "Wall time (s)", 400, legend=False),
                      'vt_scf_times')

    df = pd.DataFrame([{'Ionic step': i + 1, 'SCF step': j + 1, 'F (eV)': s['e_fr_energy'],
                        'E0 (eV)': s.get('e_0_energy')}
                       for i, step in enumerate(data.steps)
                       for j, s in enumerate(step['electronic_steps']) if 'e_fr_energy' in s])
    if not df.empty:
        _csv_button(df, "Download SCF Data (CSV)", "scf_convergence.csv", 'vt_scf_dl')


# ---------------------------------------------------------------------------------------------
# Forces and stress
# ---------------------------------------------------------------------------------------------
def render_forces(data):
    st.header("Forces and Stress")
    index = _pick_step(data, 'vt_force_step')
    step = data.steps[index]

    if 'forces' in step:
        forces, mask = _step_forces(step)
        norms = np.linalg.norm(forces, axis=1)
        labels = [f"{s}{i + 1}" for i, s in enumerate(data.symbols)]
        worst = int(np.argmax(norms))
        ediffg = data.params.get('EDIFFG', 0) or 0

        row = st.columns(4)
        row[0].metric("Max force", f"{norms[worst]:.4f} eV/Å", help=f"On atom {labels[worst]}")
        row[1].metric("RMS force", f"{np.sqrt((norms ** 2).mean()):.4f} eV/Å")
        row[2].metric("Largest on", labels[worst])
        row[3].metric("Net force", f"{np.linalg.norm(np.sum(step['forces'], axis=0)):.4f} eV/Å",
                      help="Norm of the summed forces; should be close to zero")
        if ediffg < 0:
            if norms[worst] < abs(ediffg):
                st.success(f"All forces are below |EDIFFG| = {abs(ediffg):g} eV/Å.")
            else:
                st.warning(f"{int((norms >= abs(ediffg)).sum())} atom(s) have a force above "
                           f"|EDIFFG| = {abs(ediffg):g} eV/Å.")
        if mask is not None and not mask.all():
            st.info("Selective dynamics is used: force components along fixed coordinates are set to zero here.")

        fig = go.Figure()
        for i, element in enumerate(dict.fromkeys(data.symbols)):
            idx = [j for j, s in enumerate(data.symbols) if s == element]
            fig.add_trace(go.Bar(x=[j + 1 for j in idx], y=norms[idx], name=element,
                                 marker=dict(color=COLORS[i % len(COLORS)]), customdata=[labels[j] for j in idx],
                                 hovertemplate='%{customdata}<br>|F| = %{y:.4f} eV/Å<extra></extra>'))
        if ediffg < 0:
            fig.add_hline(y=abs(ediffg), line=dict(dash='dash', color='#666666', width=1.5),
                          annotation_text="|EDIFFG|", annotation_position="top left")
        _show(_style(fig, f"Force on each atom, ionic step {index + 1}", "Atom index", "|F| (eV/Å)",
                     legend=len(set(data.symbols)) > 1), 'vt_force_atoms')

        if len(data.steps) > 1:
            history = [(i + 1, np.linalg.norm(_step_forces(s)[0], axis=1))
                       for i, s in enumerate(data.steps) if 'forces' in s]
            x = [h[0] for h in history]
            fig = go.Figure([
                _line(x, [h[1].max() for h in history], 'Max', 0, markers=len(x) <= 60,
                      hovertemplate='%{y:.4f} eV/Å'),
                _line(x, [np.sqrt((h[1] ** 2).mean()) for h in history], 'RMS', 1, markers=len(x) <= 60,
                      hovertemplate='%{y:.4f} eV/Å'),
            ])
            _style(fig, "Force evolution", "Ionic step", "Force (eV/Å)", hovermode='x unified')
            if min(h[1].max() for h in history) > 0:
                fig.update_yaxes(type='log')
            _show(fig, 'vt_force_history')

        table = pd.DataFrame({'Atom': labels, 'Fx (eV/Å)': forces[:, 0], 'Fy (eV/Å)': forces[:, 1],
                              'Fz (eV/Å)': forces[:, 2], '|F| (eV/Å)': norms})
        with st.expander("Force table"):
            st.dataframe(table, hide_index=True, width='stretch')
        _csv_button(table, "Download Forces (CSV)", f"forces_step_{index + 1}.csv", 'vt_force_dl')

    if 'stress' in step:
        st.subheader("Stress tensor")
        stress = np.asarray(step['stress'], dtype=float) * KBAR_TO_GPA
        deviator = stress - np.eye(3) * np.trace(stress) / 3
        row = st.columns(3)
        row[0].metric("Pressure", f"{np.trace(stress) / 3:.3f} GPa",
                      help="One third of the trace, in the VASP sign convention: positive means the cell "
                           "wants to expand. PSTRESS is not subtracted.")
        row[1].metric("Von Mises stress", f"{np.sqrt(1.5 * (deviator ** 2).sum()):.3f} GPa")
        row[2].metric("Largest shear", f"{np.abs(stress - np.diag(np.diag(stress))).max():.3f} GPa")
        st.dataframe(pd.DataFrame(stress, index=list('xyz'), columns=[f'{c} (GPa)' for c in 'xyz']).round(4),
                     width='stretch')

        history = [(i + 1, np.trace(s['stress']) / 3 * KBAR_TO_GPA)
                   for i, s in enumerate(data.steps) if 'stress' in s]
        if len(history) > 1:
            fig = go.Figure(_line(*zip(*history), 'Pressure', 0, markers=len(history) <= 60,
                                  hovertemplate='Ionic step %{x}<br>%{y:.3f} GPa<extra></extra>'))
            _show(_style(fig, "Pressure evolution", "Ionic step", "Pressure (GPa)", 400, legend=False),
                  'vt_pressure')


# ---------------------------------------------------------------------------------------------
# Projected DOS
# ---------------------------------------------------------------------------------------------
def _projected_series(data, mode, atoms=None):
    """Ordered {label: {spin: density}} for the requested projection."""
    series = {}
    for i, orbitals in enumerate(data.run.pdos):
        if atoms is not None and i not in atoms:
            continue
        element = data.symbols[i]
        for orbital, densities in orbitals.items():
            shell = str(orbital)[0]
            label = {'Element': element, 'Orbital type': shell,
                     'Element and orbital type': f"{element} {shell}",
                     'Individual orbitals': f"{element} {orbital}",
                     'Selected atoms': f"{element}{i + 1}"}[mode]
            target = series.setdefault(label, {})
            for spin, values in densities.items():
                target[spin] = target.get(spin, 0) + np.asarray(values)
    return series


def render_pdos(data):
    from pymatgen.electronic_structure.core import Spin
    st.header("Projected Density of States")
    run = data.run
    energies = np.asarray(run.tdos.energies) - run.efermi
    if data.noncollinear:
        st.info("Non-collinear calculation: the total (not spin-resolved) projections are shown.")

    left, right = st.columns([1, 2])
    mode = left.selectbox("Project on", ['Element', 'Element and orbital type', 'Orbital type',
                                         'Individual orbitals', 'Selected atoms'], key='vt_pdos_mode')
    atoms = None
    if mode == 'Selected atoms':
        labels = [f"{s}{i + 1}" for i, s in enumerate(data.symbols)]
        picked = right.multiselect("Atoms", labels, default=labels[:1], max_selections=len(COLORS), key='vt_pdos_atoms')
        atoms = {labels.index(p) for p in picked}
    series = _projected_series(data, mode, atoms)
    names = list(series)
    if mode != 'Selected atoms':
        chosen = right.multiselect("Contributions", names, default=names[:len(COLORS)], key=f'vt_pdos_sel_{mode}')
    else:
        chosen = names

    low, high = float(energies.min()), float(energies.max())
    left, right = st.columns([2, 1])
    window = left.slider("Energy range relative to E_F (eV)", low, high, (max(low, -10.0), min(high, 10.0))
                         if low < 10 and high > -10 else (low, high), key='vt_pdos_range')
    show_total = right.checkbox("Show total DOS", value=True, key='vt_pdos_total')
    visible = (energies >= window[0]) & (energies <= window[1])

    spins = [(Spin.up, 1)]
    if data.spin_polarized and Spin.down in run.tdos.densities:
        spins.append((Spin.down, -1))

    fig = go.Figure()
    export = {'E - E_F (eV)': energies}
    for spin, sign in spins:
        suffix = '' if len(spins) == 1 else (' up' if sign == 1 else ' down')
        total = np.asarray(run.tdos.densities[spin])
        export[f'Total{suffix}'] = total
        if show_total:
            fig.add_trace(go.Scatter(
                x=energies[visible], y=sign * total[visible], name='Total', legendgroup='Total',
                showlegend=sign == 1, mode='lines', line=dict(width=1, color='#9c9c9c'),
                fill='tozeroy', fillcolor='rgba(156,156,156,0.18)', customdata=total[visible],
                hovertemplate=f'%{{customdata:.3f}}<extra>Total{suffix}</extra>'))
        for name in chosen:
            if spin not in series[name]:
                continue
            values = series[name][spin]
            export[f'{name}{suffix}'] = values
            trace = _line(energies[visible], sign * values[visible], name, names.index(name),
                          legendgroup=name, showlegend=sign == 1, customdata=values[visible],
                          hovertemplate=f'%{{customdata:.3f}}<extra>{name}{suffix}</extra>')
            fig.add_trace(trace)
    fig.add_vline(x=0, line=dict(dash='dash', color='#666666', width=1.5), annotation_text="E_F",
                  annotation_position="top right")
    ylabel = "DOS (states/eV), spin down negative" if len(spins) == 2 else "DOS (states/eV)"
    _show(_style(fig, "Projected DOS", "E − E_F (eV)", ylabel, 600, hovermode='x unified'), 'vt_pdos_plot')
    st.caption("Projections cover only the PAW spheres, so they do not add up to the total DOS.")

    rows = []
    for name in chosen:
        for spin, sign in spins:
            if spin not in series[name]:
                continue
            density = series[name][spin][visible]
            grid = energies[visible]
            weight = np.trapezoid(density, grid)
            if abs(weight) > 1e-8:
                center = np.trapezoid(density * grid, grid) / weight
                rows.append({'Contribution': name, 'Spin': '-' if len(spins) == 1 else ('Up' if sign == 1 else 'Down'),
                             'Band centre (eV)': round(center, 4), 'States in range': round(weight, 4)})
    if rows:
        st.subheader("Band centres")
        st.caption("Centre of mass of each contribution relative to E_F, within the energy range selected above.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    _csv_button(pd.DataFrame(export), "Download PDOS (CSV)", "projected_dos.csv", 'vt_pdos_dl')


# ---------------------------------------------------------------------------------------------
# Eigenvalues and occupations
# ---------------------------------------------------------------------------------------------
def render_levels(data):
    from pymatgen.electronic_structure.core import Spin
    st.header("Band Edges and Occupations")
    run = data.run
    edges = band_edges(data)
    kpoints = np.asarray(run.actual_kpoints, dtype=float)
    fermi = run.efermi
    offset = fermi if fermi is not None else 0.0

    def kpoint(i):
        return '-' if i is None else '(' + ', '.join(f"{x:.4f}" for x in kpoints[i]) + ')'

    if not edges['known']:
        st.info("The file holds only filled or only empty bands, so no gap can be determined.")
    elif edges['metal']:
        st.info("Metallic: at least one band is only partly filled on these k-points (large smearing can also cause this).")
    else:
        direct_gaps = [c['direct'] for c in edges['channels'] if c['direct'] is not None]
        row = st.columns(4)
        row[0].metric("Band gap", f"{edges['gap']:.4f} eV")
        row[1].metric("Smallest direct gap", f"{min(direct_gaps):.4f} eV" if direct_gaps else "-",
                      help="Smallest vertical transition within one spin channel")
        row[2].metric("VBM", f"{edges['vbm']:.4f} eV", help=f"At k = {kpoint(edges['vbm_k'])}")
        row[3].metric("CBM", f"{edges['cbm']:.4f} eV", help=f"At k = {kpoint(edges['cbm_k'])}")
        kind = "direct" if edges['vbm_k'] == edges['cbm_k'] else "indirect"
        st.success(f"The gap is **{kind}**: VBM at k = {kpoint(edges['vbm_k'])}, CBM at k = {kpoint(edges['cbm_k'])}.")
    st.caption("Values refer to the k-points of this file only. A state counts as filled when its occupation "
               "is above 0.5. The band edges can lie elsewhere if the mesh misses them.")

    if len(edges['channels']) > 1:
        st.dataframe(pd.DataFrame([{
            'Spin': c['spin'],
            'VBM (eV)': round(c['vbm'], 4) if np.isfinite(c['vbm']) else None,
            'CBM (eV)': round(c['cbm'], 4) if np.isfinite(c['cbm']) else None,
            'Gap (eV)': 'Metallic' if c['metal'] else
            (f"{c['cbm'] - c['vbm']:.4f}" if np.isfinite(c['cbm'] - c['vbm']) else '-'),
        } for c in edges['channels']]), hide_index=True, width='stretch')
    moment = total_moment(data)
    if moment is not None:
        st.metric("Total magnetic moment", f"{moment:.4f} μB", help="Spin-up minus spin-down electrons")

    fig = go.Figure()
    for i, (spin, values) in enumerate(run.eigenvalues.items()):
        energy, occ = values[..., 0].ravel() - offset, values[..., 1].ravel()
        near = np.abs(energy) <= 5
        name = 'Spin up' if spin == Spin.up else 'Spin down'
        fig.add_trace(go.Scattergl(x=energy[near], y=occ[near], mode='markers', name=name,
                                   marker=dict(size=8, color=COLORS[i], opacity=0.55,
                                               symbol='circle' if i == 0 else 'diamond'),
                                   hovertemplate='%{x:.4f} eV<br>occupation %{y:.4f}<extra></extra>'))
    xlabel = "E − E_F (eV)" if fermi is not None else "Energy (eV)"
    _show(_style(fig, "Occupations near the Fermi level", xlabel, "Occupation", 420,
                 legend=len(run.eigenvalues) > 1), 'vt_occ')

    st.subheader("Bands")
    rows = []
    for spin, values in run.eigenvalues.items():
        for band in range(values.shape[1]):
            e, occ = values[:, band, 0], values[:, band, 1]
            rows.append({'Spin': 'Up' if spin == Spin.up else 'Down', 'Band': band + 1,
                         'Min (eV)': e.min(), 'Max (eV)': e.max(), 'Width (eV)': np.ptp(e),
                         'Mean occupation': occ.mean()})
    st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width='stretch', height=350)

    with st.expander(f"k-points ({len(kpoints)})"):
        st.dataframe(pd.DataFrame({'k-point': np.arange(1, len(kpoints) + 1), 'k1': kpoints[:, 0],
                                   'k2': kpoints[:, 1], 'k3': kpoints[:, 2],
                                   'Weight': run.actual_kpoints_weights}), hide_index=True, width='stretch')

    frames = []
    for spin, values in run.eigenvalues.items():
        nk, nb = values.shape[:2]
        frames.append(pd.DataFrame({
            'Spin': 'Up' if spin == Spin.up else 'Down', 'k-point': np.repeat(np.arange(1, nk + 1), nb),
            'Band': np.tile(np.arange(1, nb + 1), nk), 'Energy (eV)': values[..., 0].ravel(),
            'Occupation': values[..., 1].ravel()}))
    _csv_button(pd.concat(frames), "Download Eigenvalues (CSV)", "eigenvalues.csv", 'vt_eig_dl')


# ---------------------------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------------------------
def render_structure(data):
    from pymatgen.io.cif import CifWriter
    from pymatgen.io.vasp.inputs import Poscar
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    st.header("Final Structure")
    initial, final = data.initial_structure, data.final_structure

    symprec = st.select_slider("Symmetry tolerance (Å)", [0.001, 0.005, 0.01, 0.05, 0.1], value=0.01,
                               key='vt_symprec')
    symmetry = {}
    for name, structure in (('Initial', initial), ('Final', final)):
        try:
            analyzer = SpacegroupAnalyzer(structure, symprec=symprec)
            symmetry[name] = (f"{analyzer.get_space_group_symbol()} ({analyzer.get_space_group_number()})",
                              analyzer.get_crystal_system().capitalize())
        except Exception:
            symmetry[name] = ('Not found', '-')
    density = sum(float(s.specie.atomic_mass) for s in final) / final.lattice.volume * AMU_A3_TO_G_CM3
    row = st.columns(4)
    row[0].metric("Space group", symmetry['Final'][0])
    row[1].metric("Crystal system", symmetry['Final'][1])
    row[2].metric("Density", f"{density:.3f} g/cm³")
    row[3].metric("Volume per atom", f"{final.lattice.volume / len(final):.3f} Å³")
    if symmetry['Initial'][0] != symmetry['Final'][0]:
        st.warning(f"The space group differs from the initial structure: {symmetry['Initial'][0]} → "
                   f"{symmetry['Final'][0]}.")

    st.subheader("Lattice vectors (Å)")
    st.dataframe(pd.DataFrame(final.lattice.matrix, index=list('abc'), columns=list('xyz')).round(6), width='stretch')

    st.subheader("Atoms")
    shift = final.frac_coords - initial.frac_coords
    shift -= np.round(shift)
    displacement = np.linalg.norm(final.lattice.get_cartesian_coords(shift), axis=1)
    sites = pd.DataFrame({
        'Atom': [f"{s}{i + 1}" for i, s in enumerate(data.symbols)],
        'x (frac.)': final.frac_coords[:, 0], 'y (frac.)': final.frac_coords[:, 1], 'z (frac.)': final.frac_coords[:, 2],
        'X (Å)': final.cart_coords[:, 0], 'Y (Å)': final.cart_coords[:, 1], 'Z (Å)': final.cart_coords[:, 2],
        'Displacement (Å)': displacement,
    })
    st.dataframe(sites.round(5), hide_index=True, width='stretch')
    st.caption("Displacement is measured from the initial position with the cell change removed.")

    shortest = _shortest_distances(final)
    if shortest:
        st.subheader("Shortest distances")
        st.dataframe(pd.DataFrame(shortest), hide_index=True, width='stretch')

    st.subheader("Downloads")
    row = st.columns(4)
    clean = final.copy(site_properties={})
    row[0].download_button("CIF", str(CifWriter(clean)), file_name="final_structure.cif", type='primary', key='vt_cif')
    row[1].download_button("POSCAR", Poscar(final).get_str(), file_name="POSCAR", type='primary',
                           key='vt_poscar')
    if len(data.structures) > 1:
        row[2].download_button("Trajectory (extended XYZ)", lambda: _extxyz(data), file_name="trajectory.xyz",
                               type='primary', key='vt_xyz')
    with row[3]:
        _csv_button(sites, "Atoms (CSV)", "final_atoms.csv", 'vt_sites')


def _shortest_distances(structure, cutoff=6.0):
    if len(structure) > 500:
        return []
    i, j, _, distance = structure.get_neighbor_list(cutoff)
    pairs = {}
    symbols = [s.specie.symbol for s in structure]
    for a, b, d in zip(i, j, distance):
        key = tuple(sorted((symbols[a], symbols[b])))
        pairs.setdefault(key, []).append((d, a))
    counts = Counter(symbols)
    rows = []
    for (a, b), found in sorted(pairs.items(), key=lambda p: min(p[1])[0]):
        dmin = min(found)[0]
        close = [f for f in found if f[0] <= dmin + 0.05 and symbols[f[1]] == a]
        rows.append({'Pair': f"{a}-{b}", 'Shortest distance (Å)': round(float(dmin), 4),
                     'Neighbours per first atom (within +0.05 Å)': round(len(close) / counts[a], 2)})
    return rows


def _extxyz(data):
    lines = []
    for step in data.steps:
        structure = step.get('structure')
        if structure is None:
            continue
        forces = step.get('forces')
        lattice = ' '.join(f"{x:.8f}" for x in structure.lattice.matrix.ravel())
        props = 'species:S:1:pos:R:3' + (':forces:R:3' if forces is not None else '')
        energy = f" energy={step['e_0_energy']:.8f}" if 'e_0_energy' in step else ''
        lines.append(str(len(structure)))
        lines.append(f'Lattice="{lattice}" Properties={props}{energy} pbc="T T T"')
        for i, site in enumerate(structure):
            values = [*site.coords, *(forces[i] if forces is not None else [])]
            lines.append(f"{site.specie.symbol} " + ' '.join(f"{v:.8f}" for v in values))
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------------------------
# Molecular dynamics
# ---------------------------------------------------------------------------------------------
def render_md(data):
    st.header("Molecular Dynamics")
    frames = data.md_frames
    n_atoms = len(data.initial_structure)
    potim = float(data.params.get('POTIM', 1.0) or 1.0)
    mask = _free_mask(data.initial_structure)
    # Without fixed atoms the centre of mass motion takes three degrees of freedom.
    dof = max(int(mask.sum()) if mask is not None and not mask.all() else 3 * n_atoms - 3, 1)

    kinetic = np.array([f['energy']['kinetic'] for f in frames], dtype=float)
    potential = np.array([f['energy'].get('e_0_energy', f['energy'].get('e_fr_energy', np.nan)) for f in frames],
                         dtype=float)
    total = np.array([f['energy'].get('total', np.nan) for f in frames], dtype=float)
    temperature = 2 * kinetic / (dof * KB_EV)
    time = np.arange(1, len(frames) + 1) * potim

    skip = 0
    if len(frames) > 2:
        skip = st.slider("Equilibration steps left out of the averages", 0, len(frames) - 2, 0, key='vt_md_skip')
    row = st.columns(4)
    row[0].metric("Frames", len(frames), help=f"POTIM = {potim:g} fs")
    row[1].metric("Simulated time", f"{time[-1]:.1f} fs" if time[-1] < 1000 else f"{time[-1] / 1000:.3f} ps")
    row[2].metric("Mean temperature", f"{temperature[skip:].mean():.1f} K", help=f"{dof} degrees of freedom")
    row[3].metric("Temperature std. dev.", f"{temperature[skip:].std():.1f} K")

    fig = go.Figure(_line(time, temperature, 'Temperature', 0, hovertemplate='%{x:.1f} fs<br>%{y:.1f} K<extra></extra>'))
    start, end = data.params.get('TEBEG'), data.params.get('TEEND')
    if start is not None and data.params.get('SMASS', -3) != -3:
        end = start if end is None or end < 0 else end
        fig.add_trace(go.Scatter(x=[time[0], time[-1]], y=[start, end], mode='lines', name='Target',
                                 line=dict(dash='dash', color='#666666', width=1.5), hoverinfo='skip'))
    _show(_style(fig, "Temperature", "Time (fs)", "Temperature (K)", 420, legend=len(fig.data) > 1), 'vt_md_temp')

    left, right = st.columns(2)
    for column, values, title, key in ((left, potential, "Potential energy", 'vt_md_pot'),
                                       (right, total, "Total energy (with thermostat)", 'vt_md_tot')):
        if np.isfinite(values).any():
            with column:
                fig = go.Figure(_line(time, values, title, 0,
                                      hovertemplate='%{x:.1f} fs<br>%{y:.5f} eV<extra></extra>'))
                _show(_style(fig, title, "Time (fs)", "Energy (eV)", 400, legend=False), key)

    structures = [f.get('structure') for f in frames]
    if len(frames) > 1 and all(s is not None for s in structures):
        frac = np.array([s.frac_coords for s in structures])
        lattices = np.array([s.lattice.matrix for s in structures])
        jumps = np.diff(frac, axis=0)
        jumps -= np.round(jumps)  # unwrap periodic boundaries
        path = np.concatenate([np.zeros((1, n_atoms, 3)), np.cumsum(
            np.einsum('tai,tij->taj', jumps, lattices[1:]), axis=0)])
        if mask is None or mask.all():
            masses = np.array([float(s.specie.atomic_mass) for s in structures[0]])
            path -= np.einsum('a,tai->ti', masses / masses.sum(), path)[:, None, :]
        squared = (path ** 2).sum(axis=2)
        fig = go.Figure()
        for i, element in enumerate(dict.fromkeys(data.symbols)):
            idx = [j for j, s in enumerate(data.symbols) if s == element]
            fig.add_trace(_line(time, squared[:, idx].mean(axis=1), element, i, hovertemplate='%{y:.4f} Å²'))
        _show(_style(fig, "Mean squared displacement from the first frame", "Time (fs)", "MSD (Å²)", 420,
                     legend=len(fig.data) > 1, hovermode='x unified'), 'vt_md_msd')

    df = pd.DataFrame({'Time (fs)': time, 'Temperature (K)': temperature, 'Kinetic (eV)': kinetic,
                       'Potential (eV)': potential, 'Total (eV)': total})
    _csv_button(df, "Download MD Data (CSV)", "md_data.csv", 'vt_md_dl')


# ---------------------------------------------------------------------------------------------
# Dielectric and optical properties
# ---------------------------------------------------------------------------------------------
STATIC_TENSORS = {
    'epsilon': 'Electronic (with local fields)', 'epsilon_scf': 'Electronic (with local fields)',
    'epsilon_rpa': 'Electronic (RPA local fields)', 'epsilon_nscf': 'Electronic (no local fields)',
    'epsilon_ion': 'Ionic contribution',
}
DIEL_LABELS = {'density': 'Density-density', 'velocity': 'Current-current', 'freq_dependent': 'Dielectric function'}
DIEL_COMPONENTS = ['xx', 'yy', 'zz', 'xy', 'yz', 'zx']


def _static_tensors(data):
    found = {}
    for step in data.steps:
        for key, label in STATIC_TENSORS.items():
            if key in step and np.shape(step[key]) == (3, 3):
                found[label] = np.asarray(step[key], dtype=float)
    return found


def _spectra(data):
    return {k: v for k, v in data.run.dielectric_data.items() if len(v[0]) > 1}


def optical_functions(energy, eps1, eps2):
    """Refractive index, extinction, absorption (1/cm), reflectivity and energy loss."""
    modulus = np.hypot(eps1, eps2)
    n = np.sqrt(np.maximum(modulus + eps1, 0) / 2)
    k = np.sqrt(np.maximum(modulus - eps1, 0) / 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        loss = np.where(modulus > 0, eps2 / modulus ** 2, np.nan)
    return {
        'n': n, 'k': k, 'absorption': 2 * energy * k / HBAR_C,
        'reflectivity': ((n - 1) ** 2 + k ** 2) / ((n + 1) ** 2 + k ** 2), 'loss': loss,
    }


def render_dielectric(data):
    st.header("Dielectric and Optical Properties")

    statics = _static_tensors(data)
    if statics:
        st.subheader("Static dielectric tensors")
        for column, (label, tensor) in zip(st.columns(len(statics)), statics.items()):
            with column:
                st.metric(label, f"{np.trace(tensor) / 3:.4f}", help="One third of the trace")
                st.dataframe(pd.DataFrame(tensor, index=list('xyz'), columns=list('xyz')).round(4), width='stretch')

    if data.born_charges is not None and len(data.born_charges) == len(data.symbols):
        st.subheader("Born effective charges (e)")
        z = data.born_charges
        st.dataframe(pd.DataFrame({
            'Atom': [f"{s}{i + 1}" for i, s in enumerate(data.symbols)],
            'Z* (trace/3)': np.trace(z, axis1=1, axis2=2) / 3,
            **{f'{a}{b}': z[:, i, j] for i, a in enumerate('xyz') for j, b in enumerate('xyz')},
        }).round(4), hide_index=True, width='stretch')
        st.caption(f"Largest component of the sum over atoms: {np.abs(z.sum(axis=0)).max():.4f} e "
                   "(zero when the acoustic sum rule holds).")

    spectra = _spectra(data)
    if not spectra:
        return
    st.subheader("Frequency-dependent dielectric function")
    left, middle, right = st.columns([2, 1, 2])
    label = left.selectbox("Data set", list(spectra), format_func=lambda k: DIEL_LABELS.get(k, k), key='vt_diel_set')
    component = middle.selectbox("Component", ['Average'] + DIEL_COMPONENTS, key='vt_diel_comp')
    energy, real, imag = (np.asarray(x, dtype=float) for x in spectra[label])
    order = np.argsort(energy)
    energy, real, imag = energy[order], real[order], imag[order]
    if component == 'Average':
        eps1, eps2 = real[:, :3].mean(axis=1), imag[:, :3].mean(axis=1)
    else:
        column = DIEL_COMPONENTS.index(component)
        eps1, eps2 = real[:, column], imag[:, column]
    emax = right.slider("Maximum energy (eV)", 0.0, float(energy[-1]), min(20.0, float(energy[-1])),
                        key=f'vt_diel_max_{label}')
    visible = energy <= emax

    fig = go.Figure([_line(energy[visible], eps1[visible], 'Real part', 0, hovertemplate='%{y:.4f}'),
                     _line(energy[visible], eps2[visible], 'Imaginary part', 1, hovertemplate='%{y:.4f}')])
    _show(_style(fig, f"{DIEL_LABELS.get(label, 'Response function')} ({component})", "Energy (eV)", "ε",
                 500, hovermode='x unified'), 'vt_diel_eps')

    export = {'Energy (eV)': energy, 'Real': eps1, 'Imaginary': eps2}
    if label in DIEL_LABELS and component in ('Average', 'xx', 'yy', 'zz'):
        optics = optical_functions(energy, eps1, eps2)
        plots = [
            ("Absorption coefficient", "α (cm⁻¹)", [('α', optics['absorption'])]),
            ("Refractive index", "n, k", [('n', optics['n']), ('k (extinction)', optics['k'])]),
            ("Reflectivity at normal incidence", "R", [('R', optics['reflectivity'])]),
            ("Energy loss function", "Im(−1/ε)", [('L', optics['loss'])]),
        ]
        for start in (0, 2):
            for column, (i, (title, ylabel, curves)) in zip(st.columns(2), list(enumerate(plots))[start:start + 2]):
                with column:
                    fig = go.Figure([_line(energy[visible], y[visible], name, j, hovertemplate='%{y:.4g}')
                                     for j, (name, y) in enumerate(curves)])
                    _style(fig, title, "Energy (eV)", ylabel, 400, legend=len(curves) > 1, hovermode='x unified')
                    if i == 0:
                        fig.update_yaxes(exponentformat='power')
                    _show(fig, f'vt_diel_{i}')
        export.update({'n': optics['n'], 'k': optics['k'], 'Absorption (1/cm)': optics['absorption'],
                       'Reflectivity': optics['reflectivity'], 'Energy loss': optics['loss']})
    elif label not in DIEL_LABELS:
        st.caption("Optical constants are not derived for this data set because it is not the macroscopic "
                   "dielectric function itself.")
    _csv_button(pd.DataFrame(export), "Download Spectrum (CSV)", "dielectric_function.csv", 'vt_diel_dl')


# ---------------------------------------------------------------------------------------------
# Vibrations
# ---------------------------------------------------------------------------------------------
def vibrational_frequencies(data):
    """Gamma-point frequencies in THz; imaginary modes are negative."""
    values = -np.asarray(data.run.normalmode_eigenvals, dtype=float)
    factor = 1.0 if data.hessian_in_thz2 else VASP_TO_THZ
    return np.sign(values) * np.sqrt(np.abs(values)) * factor


def render_vibrations(data):
    st.header("Vibrational Modes at Γ")
    unit = st.radio("Units", ['cm⁻¹', 'THz', 'meV'], horizontal=True, key='vt_vib_unit')
    factor = {'cm⁻¹': THZ_TO_CM1, 'THz': 1.0, 'meV': THZ_TO_MEV}[unit]
    thz = vibrational_frequencies(data)
    order = np.argsort(-thz)
    thz = thz[order]
    vectors = np.asarray(data.run.normalmode_eigenvecs)[order]
    freq = thz * factor
    # Acoustic modes scatter around zero numerically; 0.3 THz (10 cm-1) separates them from real instabilities.
    imaginary = int((thz < -0.3).sum())

    row = st.columns(4)
    row[0].metric("Modes", len(freq))
    row[1].metric("Highest frequency", f"{freq.max():.2f} {unit}")
    row[2].metric("Imaginary modes", imaginary, help="Below −0.3 THz (−10 cm⁻¹)")
    row[3].metric("Zero-point energy", f"{thz[thz > 0].sum() * THZ_TO_MEV / 2000:.4f} eV",
                  help="Half the sum over modes with real frequency, Γ point of this cell only")
    if imaginary:
        st.warning(f"⚠️ {imaginary} imaginary mode(s): the structure is not at a minimum for these displacements.")

    colors = np.where(thz < -0.3, COLORS[7], COLORS[0])
    fig = go.Figure(go.Bar(x=np.arange(1, len(freq) + 1), y=freq, marker=dict(color=colors),
                           hovertemplate=f'Mode %{{x}}<br>%{{y:.3f}} {unit}<extra></extra>'))
    _show(_style(fig, "Mode frequencies (imaginary shown as negative)", "Mode", f"Frequency ({unit})", 450,
                 legend=False), 'vt_vib_plot')

    table = pd.DataFrame({'Mode': np.arange(1, len(thz) + 1), 'Frequency (cm⁻¹)': thz * THZ_TO_CM1,
                          'Frequency (THz)': thz, 'Energy (meV)': thz * THZ_TO_MEV})
    if vectors.shape[1] == len(data.symbols):
        weight = (vectors ** 2).sum(axis=2)
        weight = weight / weight.sum(axis=1, keepdims=True)
        for element in dict.fromkeys(data.symbols):
            idx = [i for i, s in enumerate(data.symbols) if s == element]
            table[f'{element} share (%)'] = 100 * weight[:, idx].sum(axis=1)
    st.dataframe(table.round(3), hide_index=True, width='stretch')
    st.caption("No LO-TO splitting is included. Element shares come from the squared mode eigenvectors.")
    _csv_button(table, "Download Modes (CSV)", "vibrational_modes.csv", 'vt_vib_dl')


# ---------------------------------------------------------------------------------------------
# Tab registry
# ---------------------------------------------------------------------------------------------
def available_tabs(data):
    """[(title, render function)] for the information this file really contains."""
    run = data.run
    tabs = [("🧾 Input Parameters", render_parameters)]
    if any(s['electronic_steps'] for s in data.steps):
        tabs.append(("🔁 SCF Convergence", render_scf))
    if any('forces' in s or 'stress' in s for s in data.steps):
        tabs.append(("🧲 Forces & Stress", render_forces))
    if getattr(run, 'pdos', None) and getattr(run, 'tdos', None) is not None and run.efermi is not None:
        tabs.append(("🌈 Projected DOS", render_pdos))
    if run.eigenvalues:
        tabs.append(("🪜 Band Edges", render_levels))
    tabs.append(("💎 Final Structure", render_structure))
    if data.is_md and data.md_frames:
        tabs.append(("🌡️ Molecular Dynamics", render_md))
    if _static_tensors(data) or data.born_charges is not None or _spectra(data):
        tabs.append(("💡 Dielectric & Optics", render_dielectric))
    if len(getattr(run, 'normalmode_eigenvals', [])):
        tabs.append(("🎻 Vibrations", render_vibrations))
    return tabs


@st.fragment
def render_tab(renderer, data):
    """Draw one tab; its widgets rerun only this tab, and an error stays inside it."""
    try:
        renderer(data)
    except Exception as e:
        st.error(f"This part of vasprun.xml could not be analysed: {type(e).__name__}: {e}")
