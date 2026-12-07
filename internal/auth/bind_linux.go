package auth

import "syscall"

func bindInterface(fd uintptr, t target) error {
	return syscall.BindToDevice(int(fd), t.iface.Name)
}
