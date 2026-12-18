"""Send inferred power programs to the RF generator (SCPI list or MXG AM/FM)."""
import socket

from ssrf_loop.mxg_hardware.playback import MxgPlaybackError, play_power_profile, stop_playback
from ssrf_loop.rf_profile import trim_rf_program

GEN_MODE_TCP = 'tcp'
GEN_MODE_MXG = 'mxg'
GEN_MODE_UNH = 'unh'
# Backward-compatible aliases (older configs / scripts).
GEN_MODE_LIST = GEN_MODE_TCP
GEN_MODE_AM_FM = GEN_MODE_MXG
GENERATOR_SEND_MODES = (GEN_MODE_TCP, GEN_MODE_MXG, GEN_MODE_UNH)
_LEGACY_GEN_MODES = {'list': GEN_MODE_TCP, 'am_fm': GEN_MODE_MXG}


def normalize_gen_mode(mode):
    text = str(mode or GEN_MODE_TCP).strip().lower()
    return _LEGACY_GEN_MODES.get(text, text)


def parse_address(address, default_port=5025):
    text = str(address).strip()
    if not text:
        raise ValueError('Generator address is empty')
    if text.upper().startswith('TCPIP'):
        parts = text.split('::')
        if len(parts) < 2 or not parts[1]:
            raise ValueError(f'Unrecognized VISA address {address!r}')
        port = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else default_port
        return parts[1], port
    if text.count(':') == 1:
        host, port_text = text.rsplit(':', 1)
        if port_text.isdigit():
            return host, int(port_text)
    return text, default_port


def scpi_list(frequency, amplitude, duration):
    freq = ','.join(format(float(v), '.8g') for v in frequency)
    amp = ','.join(format(float(v), '.8g') for v in amplitude)
    dwell = ','.join(format(float(duration), '.8g') for _ in range(len(frequency)))
    return (
        'SOUR:FREQ:MODE LIST',
        f'SOUR:LIST:FREQ {freq}',
        f'SOUR:LIST:POW {amp}',
        f'SOUR:LIST:DWEL {dwell}',
        '*OPC?',
    )


def send_scpi(address, commands, timeout=2.0):
    host, port = parse_address(address)
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
    except OSError as exc:
        raise RuntimeError(f'Generator {host}:{port} unreachable ({exc.strerror or exc})') from None
    try:
        sock.settimeout(timeout)
        reply = ''
        for command in commands:
            sock.sendall((command + '\n').encode('ascii'))
            if command.endswith('?'):
                reply = _read_scpi(sock)
        if reply.strip() != '1':
            raise RuntimeError(f'Generator {host}:{port} rejected the list ({reply!r})')
    finally:
        sock.close()
    return host, port


def send_list_program(address, program):
    freq = program['freq']
    powers = program['powers']
    duration = program['duration']
    host, port = send_scpi(address, scpi_list(freq, powers, duration))
    return f'sent SCPI list to {host}:{port}'


def send_am_fm_program(program, u_max, seconds, bin_us, step_us, mxg_address):
    try:
        label = play_power_profile(
            program['freq'], program['powers'], u_max, seconds,
            bin_us=bin_us, step_us=step_us, mxg_address=mxg_address, async_run=True,
        )
    except MxgPlaybackError as exc:
        raise RuntimeError(str(exc)) from exc
    return label


def send_unh_program(_program, _address):
    raise RuntimeError('UNH generator protocol is not implemented yet')


def send_program(mode, address, program, *, u_max, seconds=30.0, bin_us=51.0, step_us=15.0):
    program = trim_rf_program(program, u_max)
    if program['powers'].size == 0:
        raise ValueError('No RF bins above the power cut; nothing to send')
    mode = normalize_gen_mode(mode)
    if mode == GEN_MODE_TCP:
        return send_list_program(address, program)
    if mode == GEN_MODE_MXG:
        return send_am_fm_program(program, u_max, seconds, bin_us, step_us, address)
    if mode == GEN_MODE_UNH:
        return send_unh_program(program, address)
    raise ValueError(f'unknown generator send mode {mode!r}')


def stop_generator_output(mode):
    if normalize_gen_mode(mode) == GEN_MODE_MXG:
        stop_playback()


def _read_scpi(sock):
    chunks = []
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            break
        chunks.append(chunk)
        if b'\n' in chunk:
            break
    return b''.join(chunks).decode('ascii', errors='replace').strip()