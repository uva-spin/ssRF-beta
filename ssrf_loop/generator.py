import socket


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