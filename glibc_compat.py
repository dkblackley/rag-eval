#!/usr/bin/env python3
"""Make prebuilt .so files load on an older glibc (run_setup.slurm, vLLM env).

Hopper runs Rocky 8 (glibc 2.28), but the vllm 0.11.0 wheel's MoE kernels
(vllm/_moe_C.abi3.so) were linked against glibc 2.29 and ask for
log2@GLIBC_2.29. dlopen then fails with "version `GLIBC_2.29' not found";
vLLM swallows that ImportError, and the first MoE op dies later with
"'_moe_C' object has no attribute 'topk_softmax'".

glibc 2.29 only added new versions of functions that already existed (exp,
log, log2, pow, ... without the old SVID error handling), so the older
version computes the same thing. For every .so that needs a glibc version
newer than this host's, this script

  1. clears the version on each undefined symbol bound to such a version
     (versym -> 1, like `patchelf --clear-symbol-version`), so log2 binds to
     whatever log2 the host's libm provides, and
  2. marks the version requirement itself weak (VER_FLG_WEAK), so the loader
     no longer refuses the file because libm.so.6 lacks GLIBC_2.29.

Patches in place, only files that need it; running it again is a no-op.
A symbol the host's glibc does not have at all still fails at load time,
so the caller must check that the libraries import afterwards.

    python glibc_compat.py <file-or-dir> ...           # patch
    python glibc_compat.py --check <file-or-dir> ...   # only report; exit 1
                                                       # if anything needs it
"""
import mmap
import os
import re
import struct
import sys

SHT_DYNSYM = 11
SHT_GNU_VERNEED = 0x6FFFFFFE
SHT_GNU_VERSYM = 0x6FFFFFFF
VER_FLG_WEAK = 0x2
SHDR = struct.Struct("<IIQQQQIIQQ")   # Elf64_Shdr
VERNEED = struct.Struct("<HHIII")     # vn_version, vn_cnt, vn_file, vn_aux, vn_next
VERNAUX = struct.Struct("<IHHII")     # vna_hash, vna_flags, vna_other, vna_name, vna_next
SYM = struct.Struct("<IBBHQQ")        # Elf64_Sym


def host_glibc():
    m = re.match(r"glibc (\d+)\.(\d+)", os.confstr("CS_GNU_LIBC_VERSION") or "")
    if not m:
        sys.exit("cannot tell this host's glibc version")
    return int(m[1]), int(m[2])


def too_new(name, host):
    m = re.fullmatch(rb"GLIBC_(\d+)\.(\d+)(?:\.\d+)?", name)
    return bool(m) and (int(m[1]), int(m[2])) > host


def cstr(buf, off):
    return bytes(buf[off:buf.find(b"\0", off)])


def patch(path, host, dry=False):
    """Returns the patched 'symbol@version' names (empty if nothing to do).
    dry=True changes nothing and returns what would be patched."""
    with open(path, "rb") as f:
        head = f.read(64)
    # 64-bit little-endian ELF only (all we have on x86_64).
    if head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
        return []
    with open(path, "rb" if dry else "r+b") as f, \
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ if dry else mmap.ACCESS_WRITE) as m:
        shoff, = struct.unpack_from("<Q", m, 0x28)
        shentsize, shnum = struct.unpack_from("<HH", m, 0x3A)
        shdrs = [SHDR.unpack_from(m, shoff + i * shentsize) for i in range(shnum)]
        by_type = {s[1]: s for s in shdrs}
        if SHT_GNU_VERNEED not in by_type:
            return []

        # Version requirements: weaken the too-new glibc ones.
        vn = by_type[SHT_GNU_VERNEED]
        strtab = shdrs[vn[6]][4]
        bad = {}      # version index -> name
        weakened = []
        off = vn[4]
        for _ in range(vn[7]):
            _, cnt, _, aux, nxt = VERNEED.unpack_from(m, off)
            a = off + aux
            for _ in range(cnt):
                h, flags, other, name, anext = VERNAUX.unpack_from(m, a)
                vname = cstr(m, strtab + name)
                if too_new(vname, host):
                    bad[other] = vname.decode()
                    if not flags & VER_FLG_WEAK:
                        if not dry:
                            VERNAUX.pack_into(m, a, h, flags | VER_FLG_WEAK, other, name, anext)
                        weakened.append(bad[other])
                a += anext
            off += nxt
        if not bad:
            return []

        # Undefined symbols bound to those versions: make them unversioned.
        ds, vs = by_type[SHT_DYNSYM], by_type[SHT_GNU_VERSYM]
        dstr = shdrs[ds[6]][4]
        done = []
        for i in range(ds[5] // SYM.size):
            vo = vs[4] + 2 * i
            ver, = struct.unpack_from("<H", m, vo)
            if (ver & 0x7FFF) in bad:
                name, _, _, shndx, _, _ = SYM.unpack_from(m, ds[4] + i * SYM.size)
                if shndx == 0:
                    if not dry:
                        struct.pack_into("<H", m, vo, 1)
                    done.append(f"{cstr(m, dstr + name).decode()}@{bad[ver & 0x7FFF]}")
        if not dry:
            m.flush()
        return done or [f"(version only) {v}" for v in weakened]


def main():
    host = host_glibc()
    args = sys.argv[1:]
    dry = "--check" in args
    files = []
    for arg in (a for a in args if a != "--check"):
        if os.path.isdir(arg):
            for root, _, names in os.walk(arg):
                files += [os.path.join(root, n) for n in names if ".so" in n]
        else:
            files.append(arg)
    found = False
    for path in sorted(files):
        if os.path.isfile(path) and not os.path.islink(path):
            done = patch(path, host, dry)
            if done:
                found = True
                verb = "needs patching" if dry else "patched"
                print(f"{verb} {path} for glibc {host[0]}.{host[1]}: {', '.join(done)}")
    sys.exit(int(dry and found))


if __name__ == "__main__":
    main()
