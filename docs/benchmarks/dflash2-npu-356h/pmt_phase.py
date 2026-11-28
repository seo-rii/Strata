"""Sample Panther Lake package memory counters and IA module clocks on Windows.

    python pmt_phase.py --out sample.csv -- python serve_test.py ...

Uses Intel's read-only PMT telemetry ABI and the PTL Punit XML for GUID
0x03086000. The timestamp is the midpoint of a read on the Windows QPC clock.
"""
import argparse
import csv
import ctypes as ct
from ctypes import wintypes as wt
import struct
import subprocess
import threading
import time
import uuid


INTERFACE = uuid.UUID("3dfb2563-5c44-4c59-8d80-baea7d06e6b8")
PUNIT_GUID = 0x03086000
DWORDS = 776
HEADER = ["ns", "io_ns", "wr32", "rd32", "vpu1024", "vpu_active19m2", *[f"mhz{i}" for i in range(8)]]


class Punit:
    def __init__(self):
        self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
        self.kernel.CreateFileW.restype = wt.HANDLE
        self.kernel.DeviceIoControl.argtypes = [wt.HANDLE, wt.DWORD, ct.c_void_p, wt.DWORD, ct.c_void_p, wt.DWORD,
                                                ct.POINTER(wt.DWORD), ct.c_void_p]
        self.kernel.CloseHandle.argtypes = [wt.HANDLE]
        cfg = ct.WinDLL("cfgmgr32")
        guid = ct.create_string_buffer(INTERFACE.bytes_le)
        size = wt.ULONG()
        if cfg.CM_Get_Device_Interface_List_SizeW(ct.byref(size), guid, None, 0):
            raise OSError("cannot count Windows PMT interfaces")
        paths = ct.create_unicode_buffer(size.value)
        if cfg.CM_Get_Device_Interface_ListW(guid, None, paths, size.value, 0):
            raise OSError("cannot list Windows PMT interfaces")
        for path in paths[:].rstrip("\0").split("\0"):
            if not path:
                continue
            self.handle = self.kernel.CreateFileW(path, 0x80000000, 3, None, 3, 0, None)
            if self.handle == wt.HANDLE(-1).value:
                raise ct.WinError(ct.get_last_error())
            try:
                size, = struct.unpack("<I", self.read(0, None, 4))
                if not 8 <= size <= 65536:
                    raise ValueError("unexpected PMT discovery size")
                data = self.read(1, None, size)
                version, count = struct.unpack_from("<II", data)
                if version != 0 or count > (len(data)-8)//16:
                    raise ValueError("invalid PMT discovery response")
                for _, index, key, words in struct.iter_unpack("<4I", data[8:8+16*count]):
                    if key == PUNIT_GUID and words >= DWORDS:
                        self.request = struct.pack("<4I", 0, index, 0, DWORDS)
                        break
            finally:
                if not hasattr(self, "request"):
                    self.close()
            if hasattr(self, "request"):
                return
        raise OSError("Panther Lake Punit telemetry GUID 0x03086000 unavailable")

    def read(self, function, request, size):
        data = ct.create_string_buffer(size)
        got = wt.DWORD()
        code = (0x9998 << 16) | (1 << 14) | (function << 2)
        if not self.kernel.DeviceIoControl(self.handle, code, request, len(request or b""), data, size, ct.byref(got), None):
            raise ct.WinError(ct.get_last_error())
        if got.value != size:
            raise OSError("incomplete PMT telemetry read")
        return data.raw

    def sample(self):
        begin = time.perf_counter_ns()
        data = self.read(2, self.request, DWORDS * 4)
        end = time.perf_counter_ns()
        clocks = [100 * (word >> 24) for word in struct.unpack_from("<8I", data, 4 * 8)]
        write, read = struct.unpack_from("<QQ", data, 258 * 8)
        vpu_bytes, vpu_active = struct.unpack_from("<II", data, 387 * 8)
        return ((begin+end)//2, end-begin, write, read, vpu_bytes, vpu_active, *clocks)

    def close(self):
        self.kernel.CloseHandle(self.handle)


class Sampler:
    def __init__(self, interval=.004):
        self.punit = Punit()
        self.rows = []
        self.error = None
        self.interval = interval
        self.stop_request = threading.Event()
        self.thread = threading.Thread(target=self.collect)
        self.thread.start()

    def collect(self):
        try:
            while not self.stop_request.is_set():
                self.rows.append(self.punit.sample())
                time.sleep(self.interval)
        except Exception as exc:
            self.error = exc

    def stop(self, path):
        self.stop_request.set()
        self.thread.join()
        self.punit.close()
        if self.error:
            raise self.error
        with open(path, "w", newline="", encoding="utf-8") as dest:
            writer = csv.writer(dest)
            writer.writerow(HEADER)
            writer.writerows(self.rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--interval-ms", type=float, default=4)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.interval_ms <= 0:
        parser.error("supply a positive sampling interval and a command")
    sampler = Sampler(args.interval_ms / 1000)
    try:
        result = subprocess.run(command)
    finally:
        sampler.stop(args.out)
    raise SystemExit(result.returncode)
