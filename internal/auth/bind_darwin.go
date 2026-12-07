package auth

import "syscall"

func bindInterface(fd uintptr, t target) error {
	return syscall.SetsockoptInt(int(fd), syscall.IPPROTO_IP, syscall.IP_BOUND_IF, t.iface.Index)
}
