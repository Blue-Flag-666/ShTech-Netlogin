package auth

import (
	"context"
	"encoding/json"
	"errors"
	"image"
	"image/jpeg"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"net/url"
	"testing"
	"time"

	"github.com/Blue-Flag-666/ShTech-Netlogin/internal/config"
)

type fakeOCR struct{}

func (fakeOCR) Recognize([]byte) (string, error) { return "a2b4", nil }

func TestParsePortalURL(t *testing.T) {
	u, _ := url.Parse("https://example/auth?pushPageId=p1&ssid=s1&uaddress=10.1.2.3&ac-ip=10.9.8.7")
	p, ok := parsePortalURL(u)
	if !ok || p.PushPageID != "p1" || p.IPAddress != "10.1.2.3" || p.ACIP != "10.9.8.7" {
		t.Fatalf("unexpected parse result: %#v, %v", p, ok)
	}
}

func TestCheckAndLogin(t *testing.T) {
	ip := "127.0.0.1"
	var server *httptest.Server
	server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assertSource(t, r, ip)
		switch r.URL.Path {
		case "/probe":
			http.Redirect(w, r, server.URL+"/wrong?pushPageId=wrong&uaddress=10.2.3.4", http.StatusFound)
		case "/wrong":
		case "/portal":
			if got := r.URL.Query().Get("uaddress"); got != ip {
				t.Errorf("discovery uaddress=%q, want %q", got, ip)
			}
			http.Redirect(w, r, server.URL+"/auth?pushPageId=page&ssid=campus&uaddress="+ip+"&ac-ip=10.5.6.7", http.StatusFound)
		case "/auth":
			http.SetCookie(w, &http.Cookie{Name: "session", Value: "portal", Path: "/"})
		case "/portalauth/verificationcode":
			assertCookie(t, r, "portal")
			img := image.NewGray(image.Rect(0, 0, 8, 8))
			for i := range img.Pix {
				img.Pix[i] = 255
			}
			jpeg.Encode(w, img, nil)
		case "/portalauth/login":
			assertCookie(t, r, "portal")
			if err := r.ParseForm(); err != nil {
				t.Error(err)
			}
			for key, want := range map[string]string{"userName": "student", "userPass": "secret", "validCode": "a2b4", "uaddress": ip, "pushPageId": "page"} {
				if got := r.Form.Get(key); got != want {
					t.Errorf("%s=%q, want %q", key, got, want)
				}
			}
			json.NewEncoder(w).Encode(map[string]any{"success": true, "errorcode": "0", "data": map[string]any{}})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	cfg := config.Config{Username: "student", Password: "secret", BaseURL: server.URL, Timeout: time.Second, MaxCaptchaAttempts: 2, Probes: []config.Probe{{URL: server.URL + "/probe", Status: 204}}}
	ctx := context.Background()
	result := scan(ctx, cfg, fakeOCR{}, []target{loopbackTarget(t, ip)})[0]
	if result.Err != nil || result.State != Captive || result.Params.IPAddress != ip {
		t.Fatalf("scan() = %+v", result)
	}
	if err := result.Login(ctx); err != nil {
		t.Fatal(err)
	}
}

func TestScanKeepsExitsIndependent(t *testing.T) {
	const online, first, second = "127.0.0.1", "127.0.0.2", "127.0.0.3"
	for _, ip := range []string{first, second} {
		listener, err := net.Listen("tcp4", net.JoinHostPort(ip, "0"))
		if err != nil {
			t.Skipf("additional loopback address %s unavailable: %v", ip, err)
		}
		listener.Close()
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ip, _, _ := net.SplitHostPort(r.RemoteAddr)
		switch r.URL.Path {
		case "/probe":
			if ip == online {
				w.WriteHeader(http.StatusNoContent)
				return
			}
			http.Redirect(w, r, "/auth?pushPageId="+ip+"&uaddress="+ip, http.StatusFound)
		case "/auth":
			http.SetCookie(w, &http.Cookie{Name: "session", Value: ip, Path: "/"})
		case "/portalauth/login":
			assertCookie(t, r, ip)
			if err := r.ParseForm(); err != nil {
				t.Error(err)
			}
			if r.Form.Get("uaddress") != ip {
				t.Errorf("login for %s used source %s", r.Form.Get("uaddress"), ip)
			}
			json.NewEncoder(w).Encode(authResult{Success: true})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	cfg := config.Config{BaseURL: server.URL, Timeout: time.Second, FastLogin: true, Probes: []config.Probe{{URL: server.URL + "/probe", Status: 204}}}
	ctx := context.Background()
	results := scan(ctx, cfg, nil, []target{
		loopbackTarget(t, online), loopbackTarget(t, first), loopbackTarget(t, second),
		loopbackTarget(t, "192.0.2.1"),
	})
	if results[0].State != Online {
		t.Fatalf("online exit: %+v", results[0])
	}
	if result := results[3]; result.State != Offline || result.Err == nil {
		t.Fatalf("unavailable exit: %+v", result)
	}
	for i, ip := range []string{first, second} {
		result := results[i+1]
		if result.Err != nil || result.State != Captive || result.Params.PushPageID != ip {
			t.Fatalf("exit %s: %+v", ip, result)
		}
		if err := result.Login(ctx); err != nil {
			t.Fatal(err)
		}
	}
}

func TestSelectTargets(t *testing.T) {
	ip := netip.MustParseAddr("10.1.2.3")
	other := netip.MustParseAddr("10.1.2.4")
	first := target{iface: net.Interface{Name: "wan1"}, ip: ip}
	second := target{iface: net.Interface{Name: "wan2"}, ip: ip}
	alias := target{iface: first.iface, ip: other}
	tests := []struct {
		name       string
		candidates []target
		ip         netip.Addr
		iface      string
		want       []string
	}{
		{"auto all", []target{first, second, alias}, netip.Addr{}, "", []string{"wan1 (10.1.2.3)", "wan2 (10.1.2.3)", "wan1 (10.1.2.4)"}},
		{"auto fallback", nil, netip.Addr{}, "", []string{"默认出口"}},
		{"infer interface", []target{first, alias}, other, "", []string{"wan1 (10.1.2.4)"}},
		{"ambiguous IP", []target{first, second}, ip, "", nil},
		{"specified pair", []target{second}, ip, "wan2", []string{"wan2 (10.1.2.3)"}},
		{"wrong interface", []target{alias}, ip, "wan1", nil},
		{"no campus IP", nil, netip.Addr{}, "wan1", nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := selectTargets(tt.candidates, tt.ip, tt.iface, nil)
			if (err != nil) != (tt.want == nil) || len(got) != len(tt.want) {
				t.Fatalf("selectTargets() = %v, %v; want %v", got, err, tt.want)
			}
			for i, selected := range got {
				if selected.String() != tt.want[i] {
					t.Errorf("target %d = %s, want %s", i, selected, tt.want[i])
				}
			}
		})
	}
}

func loopbackTarget(t *testing.T, ip string) target {
	t.Helper()
	interfaces, err := net.Interfaces()
	if err != nil {
		t.Fatal(err)
	}
	for _, iface := range interfaces {
		if iface.Flags&net.FlagLoopback != 0 && iface.Flags&net.FlagUp != 0 {
			return target{iface: iface, ip: netip.MustParseAddr(ip)}
		}
	}
	t.Fatal("no loopback interface")
	return target{}
}

func assertSource(t *testing.T, r *http.Request, want string) {
	t.Helper()
	ip, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil || ip != want {
		t.Errorf("%s source = %s, want %s", r.URL.Path, r.RemoteAddr, want)
	}
}

func assertCookie(t *testing.T, r *http.Request, want string) {
	t.Helper()
	cookie, err := r.Cookie("session")
	if err != nil || cookie.Value != want {
		t.Errorf("%s session cookie = %v (%v), want %s", r.URL.Path, cookie, err, want)
	}
}

func TestLoginErrorControlFlow(t *testing.T) {
	tests := []struct {
		name      string
		responses []authResult
		permanent bool
		wantErr   bool
		wantCalls int
	}{
		{name: "bad password", responses: []authResult{{ErrorCode: "10503", Data: map[string]any{"remainTimes": "2", "lockTime": "10"}}}, permanent: true, wantErr: true, wantCalls: 1},
		{name: "locked account", responses: []authResult{{ErrorCode: "10505", Data: map[string]any{"remainLockTime": "9"}}}, permanent: true, wantErr: true, wantCalls: 1},
		{name: "captcha retry", responses: []authResult{{ErrorCode: "3010"}, {Success: true}}, wantCalls: 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			calls := 0
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/portalauth/verificationcode":
					w.Write([]byte("captcha"))
				case "/portalauth/login":
					response := tt.responses[calls]
					calls++
					json.NewEncoder(w).Encode(response)
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()

			cfg := config.Config{Username: "student", Password: "wrong", BaseURL: server.URL, Timeout: time.Second, MaxCaptchaAttempts: 3}
			a, err := newSession(cfg, fakeOCR{}, target{})
			if err != nil {
				t.Fatal(err)
			}
			err = a.Login(context.Background(), PortalParams{IPAddress: "10.2.3.4"})
			if (err != nil) != tt.wantErr {
				t.Fatalf("Login() error = %v, want error %v", err, tt.wantErr)
			}
			var permanent *PermanentError
			if errors.As(err, &permanent) != tt.permanent {
				t.Fatalf("PermanentError = %v, want %v (error: %v)", permanent != nil, tt.permanent, err)
			}
			if calls != tt.wantCalls {
				t.Fatalf("login calls = %d, want %d", calls, tt.wantCalls)
			}
		})
	}
}

func TestFastLoginSuccess(t *testing.T) {
	loginCalls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/portalauth/login" {
			t.Errorf("unexpected request to %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		loginCalls++
		if err := r.ParseForm(); err != nil {
			t.Error(err)
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		for key, want := range map[string]string{"userName": "student", "userPass": "secret", "authType": "1", "uaddress": "10.2.3.4", "agreed": "1"} {
			if got := r.Form.Get(key); got != want {
				t.Errorf("%s=%q, want %q", key, got, want)
			}
		}
		if r.Form.Has("validCode") || r.Form.Has("pushPageId") {
			t.Errorf("fast login sent captcha-only fields: %v", r.Form)
		}
		json.NewEncoder(w).Encode(authResult{Success: true})
	}))
	defer server.Close()

	cfg := config.Config{Username: "student", Password: "secret", BaseURL: server.URL, Timeout: time.Second, MaxCaptchaAttempts: 3, FastLogin: true}
	a, err := newSession(cfg, nil, target{})
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Login(context.Background(), PortalParams{IPAddress: "10.2.3.4"}); err != nil {
		t.Fatal(err)
	}
	if loginCalls != 1 {
		t.Fatalf("login calls = %d, want 1", loginCalls)
	}
}

func TestFastLoginFallsBackToCaptcha(t *testing.T) {
	loginCalls := 0
	captchaCalls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/portalauth/verificationcode":
			captchaCalls++
			w.Write([]byte("captcha"))
		case "/portalauth/login":
			loginCalls++
			if err := r.ParseForm(); err != nil {
				t.Error(err)
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			if loginCalls == 1 {
				if r.Form.Has("validCode") {
					t.Error("fast login unexpectedly sent validCode")
				}
				json.NewEncoder(w).Encode(authResult{ErrorCode: "3010"})
				return
			}
			if got := r.Form.Get("validCode"); got != "a2b4" {
				t.Errorf("validCode=%q, want a2b4", got)
			}
			json.NewEncoder(w).Encode(authResult{Success: true})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	cfg := config.Config{Username: "student", Password: "secret", BaseURL: server.URL, Timeout: time.Second, MaxCaptchaAttempts: 3, FastLogin: true}
	a, err := newSession(cfg, fakeOCR{}, target{})
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Login(context.Background(), PortalParams{IPAddress: "10.2.3.4"}); err != nil {
		t.Fatal(err)
	}
	if loginCalls != 2 || captchaCalls != 1 {
		t.Fatalf("login calls = %d, captcha calls = %d; want 2 and 1", loginCalls, captchaCalls)
	}
}

func TestFastLoginPermanentErrorDoesNotFallback(t *testing.T) {
	loginCalls := 0
	captchaCalls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/portalauth/verificationcode":
			captchaCalls++
		case "/portalauth/login":
			loginCalls++
			json.NewEncoder(w).Encode(authResult{ErrorCode: "10503", Data: map[string]any{"remainTimes": "2", "lockTime": "10"}})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	cfg := config.Config{Username: "student", Password: "wrong", BaseURL: server.URL, Timeout: time.Second, MaxCaptchaAttempts: 3, FastLogin: true}
	a, err := newSession(cfg, fakeOCR{}, target{})
	if err != nil {
		t.Fatal(err)
	}
	err = a.Login(context.Background(), PortalParams{IPAddress: "10.2.3.4"})
	var permanent *PermanentError
	if !errors.As(err, &permanent) {
		t.Fatalf("Login() error = %v, want PermanentError", err)
	}
	if loginCalls != 1 || captchaCalls != 0 {
		t.Fatalf("login calls = %d, captcha calls = %d; want 1 and 0", loginCalls, captchaCalls)
	}
}
