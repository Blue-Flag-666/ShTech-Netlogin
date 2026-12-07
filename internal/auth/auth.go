package auth

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/cookiejar"
	"net/netip"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/Blue-Flag-666/ShTech-Netlogin/internal/config"
)

const maxResponseBytes = 1 << 20

type State int

const (
	Offline State = iota
	Online
	Captive
)

func (s State) String() string {
	switch s {
	case Online:
		return "online"
	case Captive:
		return "captive"
	default:
		return "offline"
	}
}

type PortalParams struct {
	PushPageID string
	SSID       string
	IPAddress  string
	ACIP       string
	UMAC       string
}

type OCR interface {
	Recognize([]byte) (string, error)
}

type session struct {
	cfg    config.Config
	client *http.Client
	ocr    OCR
	target target
}

type Result struct {
	State  State
	Params PortalParams
	Err    error
	target target
	auth   *session
}

func (r Result) Target() string { return r.target.String() }
func (r Result) Bound() bool    { return r.target.ip.IsValid() }

func (r Result) Login(ctx context.Context) error {
	if r.auth == nil {
		return errors.New("当前出口未发现校园网认证门户")
	}
	defer r.auth.client.CloseIdleConnections()
	return r.auth.Login(ctx, r.Params)
}

type PermanentError struct{ Err error }

func (e *PermanentError) Error() string { return e.Err.Error() }
func (e *PermanentError) Unwrap() error { return e.Err }

// Scan refreshes the local addresses and probes each selected source independently.
// Captive results retain the HTTP session used to discover their portal.
func Scan(ctx context.Context, cfg config.Config, ocr OCR) ([]Result, error) {
	targets, err := targetsFor(cfg.IPAddress, cfg.Interface)
	if err != nil {
		return nil, err
	}
	return scan(ctx, cfg, ocr, targets), nil
}

func scan(ctx context.Context, cfg config.Config, ocr OCR, targets []target) []Result {
	results := make([]Result, len(targets))
	var checks sync.WaitGroup
	for i, t := range targets {
		checks.Go(func() {
			result := Result{target: t}
			a, err := newSession(cfg, ocr, t)
			if err != nil {
				result.Err = err
			} else {
				defer a.client.CloseIdleConnections()
				result.State, result.Params, result.Err = a.Check(ctx)
				if result.State == Captive {
					result.auth = a
				}
			}
			results[i] = result
		})
	}
	checks.Wait()
	return results
}

func newSession(cfg config.Config, ocr OCR, t target) (*session, error) {
	jar, err := cookiejar.New(nil)
	if err != nil {
		return nil, err
	}
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.TLSClientConfig = &tls.Config{MinVersion: tls.VersionTLS12, InsecureSkipVerify: cfg.Insecure} //nolint:gosec -- explicit opt-in compatibility switch
	if t.ip.IsValid() {
		// A proxy would perform the probe from its own egress.
		transport.Proxy = nil
		dialer := net.Dialer{
			Timeout:   cfg.Timeout,
			KeepAlive: 30 * time.Second,
			LocalAddr: &net.TCPAddr{IP: t.ip.AsSlice()},
			Control: func(_, _ string, conn syscall.RawConn) error {
				var bindErr error
				if err := conn.Control(func(fd uintptr) {
					bindErr = bindInterface(fd, t)
				}); err != nil {
					return err
				}
				if bindErr != nil {
					return fmt.Errorf("绑定网络接口 %q: %w", t.iface.Name, bindErr)
				}
				return nil
			},
		}
		transport.DialContext = func(ctx context.Context, _, address string) (net.Conn, error) {
			return dialer.DialContext(ctx, "tcp4", address)
		}
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	return &session{
		cfg:    cfg,
		ocr:    ocr,
		client: &http.Client{Timeout: cfg.Timeout, Jar: jar, Transport: transport},
		target: t,
	}, nil
}

func (a *session) Check(ctx context.Context) (State, PortalParams, error) {
	var errs []error
	for _, probe := range a.cfg.Probes {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, probe.URL, nil)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		resp, err := a.client.Do(req)
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", probe.URL, err))
			continue
		}
		body, readErr := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
		resp.Body.Close()
		if readErr != nil {
			errs = append(errs, readErr)
			continue
		}

		if params, ok := parsePortalURL(resp.Request.URL); ok {
			if err := a.checkPortalAddress(params); err != nil {
				errs = append(errs, err)
				continue
			}
			return Captive, params, nil
		}
		if resp.StatusCode == probe.Status && (probe.Contains == "" || strings.Contains(string(body), probe.Contains)) {
			return Online, PortalParams{}, nil
		}
		errs = append(errs, fmt.Errorf("%s 返回 HTTP %d，最终地址 %s", probe.URL, resp.StatusCode, resp.Request.URL.Redacted()))
	}

	if a.target.ip.IsValid() {
		params, err := a.discoverDirect(ctx)
		if err == nil {
			return Captive, params, nil
		}
		errs = append(errs, err)
	}
	if len(errs) == 0 {
		return Offline, PortalParams{}, errors.New("未配置连通性探测地址")
	}
	return Offline, PortalParams{}, errors.Join(errs...)
}

func parsePortalURL(u *url.URL) (PortalParams, bool) {
	q := u.Query()
	params := PortalParams{
		PushPageID: q.Get("pushPageId"), SSID: q.Get("ssid"),
		IPAddress: q.Get("uaddress"), ACIP: q.Get("ac-ip"), UMAC: q.Get("umac"),
	}
	return params, params.PushPageID != "" && params.IPAddress != ""
}

func (a *session) discoverDirect(ctx context.Context) (PortalParams, error) {
	u := a.cfg.BaseURL + "/portal?uaddress=" + url.QueryEscape(a.target.ip.String()) + "&ac-ip=0"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return PortalParams{}, err
	}
	resp, err := a.client.Do(req)
	if err != nil {
		return PortalParams{}, fmt.Errorf("连接认证门户: %w", err)
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, io.LimitReader(resp.Body, maxResponseBytes))
	if params, ok := parsePortalURL(resp.Request.URL); ok {
		if err := a.checkPortalAddress(params); err != nil {
			return PortalParams{}, err
		}
		return params, nil
	}
	return PortalParams{}, fmt.Errorf("认证门户未返回登录参数 (HTTP %d)", resp.StatusCode)
}

func (a *session) checkPortalAddress(params PortalParams) error {
	if a.target.ip.IsValid() {
		address, err := netip.ParseAddr(params.IPAddress)
		if err != nil || address.Unmap() != a.target.ip {
			return fmt.Errorf("门户返回的客户端地址 %q 与绑定地址 %s 不一致", params.IPAddress, a.target.ip)
		}
	}
	return nil
}

func (a *session) Login(ctx context.Context, params PortalParams) error {
	if err := a.checkPortalAddress(params); err != nil {
		return err
	}
	if a.cfg.FastLogin {
		result, err := a.submitFast(ctx, params)
		if err == nil {
			if result.Success {
				return nil
			}
			if err := permanentLoginError(result); err != nil {
				return err
			}
		}
	}

	if a.ocr == nil {
		return errors.New("验证码识别器未初始化")
	}
	for attempt := 1; attempt <= a.cfg.MaxCaptchaAttempts; attempt++ {
		image, err := a.fetchCaptcha(ctx, params)
		if err != nil {
			return err
		}
		code, err := a.ocr.Recognize(image)
		if err != nil {
			return fmt.Errorf("识别验证码: %w", err)
		}
		if code == "" {
			continue
		}

		result, err := a.submit(ctx, params, code)
		if err != nil {
			return err
		}
		if result.Success {
			return nil
		}
		switch result.ErrorCode {
		case "3010":
			continue
		default:
			if err := permanentLoginError(result); err != nil {
				return err
			}
			message := result.Message
			if message == "" {
				message = "门户返回未知错误"
			}
			return fmt.Errorf("%s (errorcode=%s)", message, result.ErrorCode)
		}
	}
	return fmt.Errorf("验证码连续 %d 次识别失败", a.cfg.MaxCaptchaAttempts)
}

func permanentLoginError(result authResult) error {
	switch result.ErrorCode {
	case "10505":
		return &PermanentError{fmt.Errorf("账号已锁定，剩余 %s 分钟", stringField(result.Data, "remainLockTime"))}
	case "10503":
		if result.Data == nil {
			return &PermanentError{errors.New("账号不存在")}
		}
		return &PermanentError{fmt.Errorf("密码错误；再错 %s 次将锁定 %s 分钟", stringField(result.Data, "remainTimes"), stringField(result.Data, "lockTime"))}
	default:
		return nil
	}
}

func (a *session) fetchCaptcha(ctx context.Context, params PortalParams) ([]byte, error) {
	q := url.Values{"uaddress": {params.IPAddress}, "date": {strconv.FormatInt(time.Now().UnixMilli(), 10)}}
	if params.ACIP != "" {
		q.Set("acip", params.ACIP)
	}
	if params.UMAC != "" {
		q.Set("umac", params.UMAC)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.cfg.BaseURL+"/portalauth/verificationcode?"+q.Encode(), nil)
	if err != nil {
		return nil, err
	}
	resp, err := a.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("获取验证码: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("获取验证码: HTTP %d", resp.StatusCode)
	}
	return io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
}

type authResult struct {
	Success   bool           `json:"success"`
	ErrorCode string         `json:"errorcode"`
	Message   string         `json:"message"`
	Data      map[string]any `json:"data"`
}

func (a *session) submitFast(ctx context.Context, p PortalParams) (authResult, error) {
	form := url.Values{
		"userName": {a.cfg.Username},
		"userPass": {a.cfg.Password},
		"authType": {"1"},
		"uaddress": {p.IPAddress},
		"agreed":   {"1"},
	}
	return a.submitForm(ctx, form)
}

func (a *session) submit(ctx context.Context, p PortalParams, code string) (authResult, error) {
	form := url.Values{
		"pushPageId": {p.PushPageID}, "userPass": {a.cfg.Password}, "authType": {"1"},
		"ssid": {p.SSID}, "uaddress": {p.IPAddress}, "umac": {p.UMAC}, "acip": {p.ACIP},
		"agreed": {"1"}, "validCode": {code}, "userName": {a.cfg.Username},
		"esn": {""}, "apmac": {""}, "armac": {""}, "accessMac": {""},
		"businessType": {""}, "registerCode": {""}, "questions": {""},
		"dynamicValidCode": {""}, "dynamicRSAToken": {""},
	}
	return a.submitForm(ctx, form)
}

func (a *session) submitForm(ctx context.Context, form url.Values) (authResult, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, a.cfg.BaseURL+"/portalauth/login", strings.NewReader(form.Encode()))
	if err != nil {
		return authResult{}, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json, text/plain, */*")
	resp, err := a.client.Do(req)
	if err != nil {
		return authResult{}, fmt.Errorf("提交登录: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return authResult{}, fmt.Errorf("提交登录: HTTP %d", resp.StatusCode)
	}
	var result authResult
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxResponseBytes)).Decode(&result); err != nil {
		return authResult{}, fmt.Errorf("解析登录响应: %w", err)
	}
	return result, nil
}

func stringField(data map[string]any, name string) string {
	if value, ok := data[name]; ok {
		return fmt.Sprint(value)
	}
	return "?"
}
