package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/Blue-Flag-666/ShTech-Netlogin/internal/auth"
	"github.com/Blue-Flag-666/ShTech-Netlogin/internal/captcha"
	"github.com/Blue-Flag-666/ShTech-Netlogin/internal/config"
)

var version = "dev"

func main() {
	if err := run(); err != nil {
		log.Printf("错误: %v", err)
		os.Exit(1)
	}
}

func run() error {
	command := "login"
	args := os.Args[1:]
	if len(args) > 0 && args[0] != "" && args[0][0] != '-' {
		command, args = args[0], args[1:]
	}
	defaultPath, defaultPathErr := config.DefaultPath()
	program := filepath.Base(os.Args[0])
	flags := flag.NewFlagSet(program, flag.ContinueOnError)
	// Handle flag.ErrHelp explicitly so help goes to stdout and exits successfully.
	flags.Usage = func() {}
	configPath := flags.String("config", defaultPath, "配置文件路径")
	baseURL := flags.String("base-url", "", "覆盖认证门户地址")
	interval := flags.Duration("interval", 0, "watch 检查间隔，例如 30s")
	timeout := flags.Duration("timeout", 0, "单次网络请求超时")
	insecure := flags.Bool("insecure", false, "跳过门户 TLS 证书校验（不推荐）")
	noFastLogin := flags.Bool("no-fast-login", false, "禁用无验证码快速登录")
	ipAddress := flags.String("ip", "", "绑定本机校园网 IPv4 源地址")
	interfaceName := flags.String("interface", "", "绑定校园网出口接口")
	if command == "help" || (len(args) == 1 && (args[0] == "-h" || args[0] == "--help")) {
		printHelp(program, flags)
		return nil
	}
	switch command {
	case "version":
		fmt.Println(version)
		return nil
	case "sample-config":
		fmt.Println(config.Sample())
		return nil
	case "login", "watch", "status":
	default:
		return fmt.Errorf("未知命令 %q，请运行 %s help 查看用法", command, program)
	}
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			printHelp(program, flags)
			return nil
		}
		return err
	}
	if flags.NArg() != 0 {
		return fmt.Errorf("无法识别的参数: %v", flags.Args())
	}
	if defaultPathErr != nil && *configPath == "" {
		return defaultPathErr
	}

	created, err := config.Ensure(*configPath)
	if err != nil {
		return err
	}
	if created {
		log.Printf("已创建配置文件 %s；登录前请填写学号和密码", *configPath)
	}

	cfg, err := config.Load(*configPath)
	if err != nil {
		return err
	}
	if *baseURL != "" {
		cfg.BaseURL = *baseURL
	}
	if *interval > 0 {
		cfg.Interval = *interval
	}
	if *timeout > 0 {
		cfg.Timeout = *timeout
	}
	if *insecure {
		cfg.Insecure = true
	}
	if *noFastLogin {
		cfg.FastLogin = false
	}
	cfg.OverrideNetwork(*ipAddress, *interfaceName)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if command == "status" {
		results, err := auth.Scan(ctx, cfg, nil)
		if err != nil {
			return err
		}
		var errs []error
		for _, result := range results {
			if result.Bound() {
				fmt.Printf("%s %s\n", result.Target(), result.State)
			} else if result.State == auth.Captive {
				fmt.Printf("%s (%s)\n", result.State, result.Params.IPAddress)
			} else if result.Err == nil {
				fmt.Println(result.State)
			}
			if result.Err != nil {
				errs = append(errs, fmt.Errorf("%s: %w", result.Target(), result.Err))
			}
		}
		return errors.Join(errs...)
	}
	if err := cfg.ValidateCredentials(); err != nil {
		return err
	}
	recognizer, err := captcha.New()
	if err != nil {
		return err
	}
	if command == "login" {
		return loginOnce(ctx, cfg, recognizer)
	}
	return watch(ctx, cfg, recognizer)
}

func printHelp(program string, flags *flag.FlagSet) {
	fmt.Printf(`上海科技大学校园网自动登录工具

用法
  %[1]s [login|watch|status] [选项]
  %[1]s sample-config
  %[1]s version
  %[1]s help

命令
  login          检测网络，需要认证时登录（默认命令）
  watch          持续监测，掉线后自动登录
  status         查看各出口的网络状态
  sample-config  输出 JSON 配置示例
  version        输出版本
  help           显示此帮助

选项
  -h, --help
        显示此帮助
`, program)
	flags.SetOutput(os.Stdout)
	flags.PrintDefaults()
}

func loginOnce(ctx context.Context, cfg config.Config, ocr auth.OCR) error {
	results, err := auth.Scan(ctx, cfg, ocr)
	if err != nil {
		return fmt.Errorf("检测网络状态: %w", err)
	}
	var errs []error
	for _, result := range results {
		switch result.State {
		case auth.Online:
			log.Printf("%s 网络已经连通，无需登录", result.Target())
		case auth.Captive:
			if err := loginTarget(ctx, result); err != nil {
				errs = append(errs, err)
				var permanent *auth.PermanentError
				if errors.As(err, &permanent) {
					return errors.Join(errs...)
				}
			}
		case auth.Offline:
			errs = append(errs, fmt.Errorf("%s 检测失败: %w", result.Target(), result.Err))
		}
	}
	return errors.Join(errs...)
}

func loginTarget(ctx context.Context, result auth.Result) error {
	log.Printf("%s 需要认证，正在为 %s 登录", result.Target(), result.Params.IPAddress)
	if err := result.Login(ctx); err != nil {
		return fmt.Errorf("%s 登录失败: %w", result.Target(), err)
	}
	log.Printf("%s 登录成功", result.Target())
	return nil
}

func watch(ctx context.Context, cfg config.Config, ocr auth.OCR) error {
	log.Printf("开始监测网络，检查间隔 %s", cfg.Interval)
	last := make(map[string]auth.State)
	var lastSelectionError string
	for {
		results, err := auth.Scan(ctx, cfg, ocr)
		if ctx.Err() != nil {
			return nil
		}
		if err != nil {
			if err.Error() != lastSelectionError {
				log.Printf("网络检测失败: %v", err)
			}
			lastSelectionError = err.Error()
		} else {
			lastSelectionError = ""
		}
		current := make(map[string]auth.State, len(results))
		for _, result := range results {
			name := result.Target()
			previous, known := last[name]
			current[name] = result.State
			switch result.State {
			case auth.Offline:
				if !known || previous != auth.Offline {
					log.Printf("%s 网络检测失败: %v", name, result.Err)
				}
			case auth.Online:
				if !known || previous != auth.Online {
					log.Printf("%s 网络已连通", name)
				}
			case auth.Captive:
				if err := loginTarget(ctx, result); err != nil {
					if ctx.Err() != nil {
						return nil
					}
					var permanent *auth.PermanentError
					if errors.As(err, &permanent) {
						return err
					}
					log.Printf("%v，将稍后重试", err)
				} else {
					current[name] = auth.Online
				}
			}
		}
		last = current

		timer := time.NewTimer(cfg.Interval)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil
		case <-timer.C:
		}
	}
}
