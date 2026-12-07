package auth

import (
	"errors"
	"fmt"
	"net"
	"net/netip"
	"strings"
)

var campusNetwork = netip.MustParsePrefix("10.0.0.0/8")

type target struct {
	iface net.Interface
	ip    netip.Addr
}

func (t target) String() string {
	if !t.ip.IsValid() {
		return "默认出口"
	}
	return fmt.Sprintf("%s (%s)", t.iface.Name, t.ip)
}

func targetsFor(cfgIP, cfgInterface string) ([]target, error) {
	var ip netip.Addr
	if cfgIP = strings.TrimSpace(cfgIP); cfgIP != "" {
		parsed, err := netip.ParseAddr(cfgIP)
		if err != nil || !campusNetwork.Contains(parsed.Unmap()) {
			return nil, fmt.Errorf("ip 必须是 10.0.0.0/8 内的 IPv4 地址: %q", cfgIP)
		}
		ip = parsed.Unmap()
	}

	var interfaces []net.Interface
	name := strings.TrimSpace(cfgInterface)
	if name != "" {
		iface, err := net.InterfaceByName(name)
		if err != nil {
			return nil, fmt.Errorf("查找网络接口 %q: %w", name, err)
		}
		if iface.Flags&net.FlagUp == 0 {
			return nil, fmt.Errorf("网络接口 %q 未启用", name)
		}
		interfaces = []net.Interface{*iface}
	} else {
		var err error
		interfaces, err = net.Interfaces()
		if err != nil {
			return nil, fmt.Errorf("枚举网络接口: %w", err)
		}
	}

	var candidates []target
	var errs []error
	for _, iface := range interfaces {
		if iface.Flags&net.FlagUp == 0 || (name == "" && !ip.IsValid() && iface.Flags&net.FlagLoopback != 0) {
			continue
		}
		addrs, err := iface.Addrs()
		if err != nil {
			errs = append(errs, fmt.Errorf("读取网络接口 %q 的地址: %w", iface.Name, err))
			continue
		}
		seen := make(map[netip.Addr]bool)
		for _, addr := range addrs {
			prefix, err := netip.ParsePrefix(addr.String())
			if err != nil {
				continue
			}
			address := prefix.Addr().Unmap()
			if campusNetwork.Contains(address) && !seen[address] {
				seen[address] = true
				candidates = append(candidates, target{iface: iface, ip: address})
			}
		}
	}
	return selectTargets(candidates, ip, name, errors.Join(errs...))
}

func selectTargets(candidates []target, ip netip.Addr, name string, lookupErr error) ([]target, error) {
	if ip.IsValid() {
		var selected []target
		for _, candidate := range candidates {
			if candidate.ip == ip {
				selected = append(selected, candidate)
			}
		}
		switch len(selected) {
		case 0:
			if lookupErr != nil {
				return nil, lookupErr
			}
			if name != "" {
				return nil, fmt.Errorf("IPv4 地址 %s 未配置在网络接口 %q 上", ip, name)
			}
			return nil, fmt.Errorf("本机已启用的网络接口没有 IPv4 地址 %s", ip)
		case 1:
			return selected, nil
		default:
			return nil, fmt.Errorf("多个网络接口使用 IPv4 地址 %s，请同时指定 interface", ip)
		}
	}
	if len(candidates) > 0 {
		return candidates, nil
	}
	if lookupErr != nil {
		return nil, lookupErr
	}
	if name != "" {
		return nil, fmt.Errorf("网络接口 %q 没有 10.0.0.0/8 IPv4 地址", name)
	}
	return []target{{}}, nil
}
