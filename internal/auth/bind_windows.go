package auth

import (
	"encoding/binary"
	"syscall"
)

func bindInterface(fd uintptr, t target) error {
	const ipUnicastIF = 31
	// Winsock expects the IPv4 interface index in network byte order.
	index := [4]byte{}
	binary.BigEndian.PutUint32(index[:], uint32(t.iface.Index))
	return syscall.SetsockoptInt(syscall.Handle(fd), syscall.IPPROTO_IP, ipUnicastIF, int(binary.NativeEndian.Uint32(index[:])))
}
