import hashlib
import json
import os
import socket
import struct
from pathlib import Path


HELLO, READY, CREDIT, ITEM, SKIP, END, ERROR = range(1, 8)


def read_frame(reader):
    size, kind = struct.unpack('<IB', reader.read(5))
    if not 1 <= size <= 2**24:
        raise ValueError(f'invalid frame size: {size}')
    payload = reader.read(size - 1)
    if len(payload) != size - 1:
        raise EOFError('short Loader frame')
    if kind == ERROR:
        raise RuntimeError(payload.decode(errors='replace'))
    return kind, payload


def records(name):
    address = os.environ['KAIRO_STREAM_' + name.upper()]
    if address.startswith('unix:'):
        sock = socket.socket(socket.AF_UNIX)
        sock.connect(address[5:])
    elif address.startswith('tcp:'):
        host, port = address[4:].rsplit(':', 1)
        sock = socket.create_connection((host, int(port)))
    else:
        raise ValueError(address)
    data = None
    with sock, sock.makefile('rb') as reader:
        sock.settimeout(180)
        hello = json.dumps(dict(version=1, rank=0, world=1)).encode()
        sock.sendall(struct.pack('<IB', len(hello) + 1, HELLO) + hello)
        kind, payload = read_frame(reader)
        if kind != READY or json.loads(payload)['world'] != 1:
            raise RuntimeError('expected one Loader rank')
        sock.sendall(struct.pack('<IBI', 5, CREDIT, 2))
        while True:
            kind, payload = read_frame(reader)
            if kind == END:
                break
            if kind != ITEM or data is not None:
                raise ValueError((name, kind))
            record, sub, flags = struct.unpack_from('<QIB', payload)
            if (record, sub, flags & 1) != (0, 0, 1):
                raise ValueError((name, record, sub, flags))
            data = payload[13:]
    if not data:
        raise ValueError(f'empty stream: {name}')
    rows = data.splitlines()
    print('Loader', name, len(rows), hashlib.sha256(data).hexdigest(), flush=True)
    return rows


def fixture(name):
    expected = Path(__file__).with_name(name + '.txt').read_bytes().splitlines()
    rows = records(name)
    if rows != expected:
        raise ValueError(f'{name}: fixture contents or order changed')
    return [row.decode() for row in rows]


if __name__ == '__main__':
    fixture('phrases')
    fixture('translations')
    events = [json.loads(row) for row in records('traffic')]
    assert len(events) == 795 and sum('analyze' in q for q, response in events) == 374
    flags, = records('flags')
    args = json.loads(flags)
    print('daemon flags', args)
    (Path(os.environ['KAIRO_OUTPUT_DIR']) / 'counts.json').write_text(
        json.dumps({'traffic': len(events), 'args': args})
    )
