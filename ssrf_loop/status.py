def _gap(text, width):
    return text if len(text) >= width else text.rjust(width)


def eta_text(value):
    if value is None:
        return _gap('--', 8)
    return f'{max(0.0, float(value)):7.2f}s'


def pct_text(value):
    if value is None:
        return _gap('--', 9)
    return f'{100.0 * float(value):+8.2f}%'


def ms_text(seconds):
    if seconds is None:
        return _gap('--', 8)
    ms = 1000.0 * float(seconds)
    if ms < 10.0:
        text = f'{ms:.1f} ms'
    elif seconds < 1.0:
        text = f'{ms:.0f} ms'
    else:
        text = f'{float(seconds):.2f} s'
    return _gap(text, 8)


def status_text(snap):
    """Three readable rows for the header panel (monospace-aligned fields)."""
    if snap.get('acq_n') is None:
        sweep = 'sweep —'
    else:
        sweep = f"sweep {int(snap['acq_n'])}/{int(snap['acq_need'])}"
    pq = snap.get('pq')
    clock = (
        f"Clock     cycles {int(snap['cycles'])}"
        f"  ·  RF pending {int(snap['rf_pending'])}  ETA {eta_text(snap.get('rf_eta')).strip()}"
        f"  ·  NMR pending {int(snap['nmr_pending'])}  ETA {eta_text(snap.get('nmr_eta')).strip()}"
        f"  ·  {sweep}"
    )
    pol = (
        f"Polariz.  model P {pct_text(None if pq is None else pq[0]).strip()}"
        f"   Q {pct_text(None if pq is None else pq[1]).strip()}"
        f"  ·  true P {pct_text(snap.get('true_p')).strip()}"
        f"   true Q {pct_text(snap.get('true_q')).strip()}"
    )
    infer = (
        f"Infer     P/Q {ms_text(snap.get('pq_dt')).strip()}"
        f"  ·  program {ms_text(snap.get('pulse_dt')).strip()}"
        f"  ·  RF send delay {float(snap.get('rf_delay', 0.0)):5.2f} s"
    )
    return '\n'.join((clock, pol, infer))


def detail_text(snap):
    """Second line under metrics: sim burn state or instrument listen/send."""
    if snap.get('err'):
        return ''
    if snap.get('instrument'):
        listen = snap.get('nmr_listen') or 'NMR socket'
        tail = snap.get('sent') or 'generator not sent yet'
        if snap.get('model_input') == 'sim':
            return (f"Instrument  {listen}  ·  model input SIMULATED (LabVIEW sets the pace: "
                    f"{int(snap.get('nmr_real_n') or 0)} spectra)  ·  {snap.get('burn') or ''}  ·  {tail}")
        return f"Instrument  {listen}  ·  {tail}"
    burn = str(snap.get('burn') or '')
    sent = snap.get('sent')
    return f"{burn}  ·  {sent}" if sent else burn