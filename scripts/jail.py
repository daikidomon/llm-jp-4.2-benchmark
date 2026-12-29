#!/usr/bin/env python3
"""AI が書いたコードを採点するときの囲い。Linux の Landlock を使うので、管理者権限も Docker も要らない。

指定した場所だけ読み書きでき、TCP は、指定したポートへの接続だけを通す。子プロセスにも効く。
usage: jail.py --ro 読むだけの場所.. --rw 読み書きする場所.. --port ポート.. -- コマンド 引数..
       jail.py --check        この Linux で使えるかどうかを調べる

止めないもの: UDP、ほかのプロセスへの信号、メモリや CPU の使いすぎ。
悪意のあるコードを動かす前提なら、専用のユーザーやコンテナも合わせて使ってください。
"""
import argparse
import ctypes
import os
import sys

libc = ctypes.CDLL(None, use_errno=True)
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446   # landlock_* のシステムコール番号
RULE_PATH, RULE_PORT = 1, 2
EXECUTE, WRITE_FILE, READ_FILE, READ_DIR, TRUNCATE, IOCTL_DEV = 1, 2, 4, 8, 1 << 14, 1 << 15
BIND_TCP, CONNECT_TCP = 1, 2


class Ruleset(ctypes.Structure):
    _fields_ = [("fs", ctypes.c_uint64), ("net", ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int32)]


class PortRule(ctypes.Structure):
    _fields_ = [("access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


def call(*args):
    r = libc.syscall(*args)
    if r < 0:
        sys.exit(f"Landlock の設定に失敗しました: {os.strerror(ctypes.get_errno())}")
    return r


def main():
    abi = libc.syscall(CREATE_RULESET, None, 0, 1)
    if abi < 4:
        sys.exit(f"この Linux では囲いを作れません（Landlock ABI {abi}。TCP を絞るには 4 以上、カーネル 6.7 以降が必要）")
    if sys.argv[1:] == ["--check"]:
        return print(f"囲いを使えます（Landlock ABI {abi}）")

    p = argparse.ArgumentParser()
    p.add_argument("--ro", nargs="*", default=[])
    p.add_argument("--rw", nargs="*", default=[])
    p.add_argument("--port", nargs="*", type=int, default=[])
    i = sys.argv.index("--")
    a, cmd = p.parse_args(sys.argv[1:i]), sys.argv[i + 1:]

    fs_all = (1 << 16) - 1 if abi >= 5 else (1 << 15) - 1          # ABI 5 で IOCTL_DEV が増えた
    on_file = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | (IOCTL_DEV if abi >= 5 else 0)   # ファイルに付けられる権限
    rules = Ruleset(fs_all, BIND_TCP | CONNECT_TCP)                 # ここに書いた操作は、許可したもの以外すべて禁止
    fd = call(CREATE_RULESET, ctypes.byref(rules), ctypes.sizeof(rules), 0)

    def allow(path, access):
        if not os.path.exists(path):
            return
        f = os.open(path, os.O_PATH | os.O_CLOEXEC)
        rule = PathRule(access if os.path.isdir(path) else access & on_file, f)
        call(ADD_RULE, fd, RULE_PATH, ctypes.byref(rule), 0)
        os.close(f)

    for path in a.ro:
        allow(path, EXECUTE | READ_FILE | READ_DIR)
    for path in a.rw:
        allow(path, fs_all)
    for port in a.port:
        rule = PortRule(CONNECT_TCP, port)
        call(ADD_RULE, fd, RULE_PORT, ctypes.byref(rule), 0)

    if libc.prctl(38, 1, 0, 0, 0) != 0:                             # PR_SET_NO_NEW_PRIVS
        sys.exit("no_new_privs を設定できませんでした")
    call(RESTRICT_SELF, fd, 0)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
