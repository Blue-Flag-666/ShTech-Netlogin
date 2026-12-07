//go:build !linux && !windows && !darwin

package auth

import (
	"fmt"
	"runtime"
)

func bindInterface(_ uintptr, _ target) error {
	return fmt.Errorf("%s 不支持绑定网络接口", runtime.GOOS)
}
