# 远程 VS Code Server 中使用 Codex：迁移清单

此方案通过回环 HTTP 代理转发 Codex **远程端**的网络请求（例如使用 Mihomo/Clash）。它不会安装代理，也不要求启用 TUN。配置环境变量后，必须重启远程 VS Code Server 和 Codex 扩展宿主。

## 更换远程主机或容器时的清单

1. **选择代理的运行位置。**
   - 代理运行在远程主机：让其 HTTP/混合端口监听 `127.0.0.1:7897`。
   - 代理运行在本地电脑：通过 SSH **反向端口转发**，把本地 Clash 的 HTTP/混合端口转发到远程主机的回环端口。在本地 SSH 配置中，为对应的主机别名添加：

     ```sshconfig
     Host your-remote-alias
         RemoteForward 17897 127.0.0.1:7897
         ExitOnForwardFailure yes
     ```

     此处 `7897` 是本地电脑的 Clash 端口，`17897` 是远程主机上的回环端口。远程 SSH 服务必须允许 TCP 转发。不要将转发的代理绑定到公网网卡。

2. **将 `setup_codex_proxy.sh` 复制到远程主机**，并以运行 VS Code Server 的同一用户执行：

   ```bash
   bash setup_codex_proxy.sh
   ```

   如果代理主机或端口不同：

   ```bash
   bash setup_codex_proxy.sh --host 127.0.0.1 --port 17897
   ```

   使用 `--check-only` 可检查现有监听端口和认证域名连通性，而不写入 `~/.bashrc`。脚本会检查 TCP 连通性、报告 `/dev/net/tun` 是否存在、通过代理测试 `https://auth.openai.com/`，并以幂等方式更新当前用户 `~/.bashrc` 中由脚本管理的标记区块。

3. **重启远程 VS Code Server。** 先保存工作，然后在本地 VS Code 中运行 **Remote-SSH: Kill VS Code Server on Host...**，选择此主机并重新连接。仅重载窗口或扩展宿主时，它们可能仍继承旧 Server 的环境变量。

4. **在新的远程终端中验证：**

   ```bash
   printf 'HTTPS_PROXY=%s\n' "$HTTPS_PROXY"
   curl --noproxy "" --proxy "$HTTPS_PROXY" --connect-timeout 10 --max-time 25 \
     -o /dev/null -w 'auth.openai.com HTTP %{http_code}\n' \
     https://auth.openai.com/
   ```

   `HTTPS_PROXY` 应包含选定的回环代理地址；认证域名请求应返回 HTTP 2xx/3xx。HTTP 403 表示请求到达了服务但被拒绝，并不能证明 OAuth 一定能成功。如果登录仍失败，请查看**本次新启动**的 Codex 日志。

## 环境变量

脚本会将 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY` 及其小写形式设置为选定的 HTTP 代理地址。脚本会保留已有的 `NO_PROXY` / `no_proxy` 条目，并只添加一次 `localhost`、`127.0.0.1` 和 `::1`，让本机回调与服务继续走本地连接。

默认代理端口是 `7897`；用 `--port` 修改。默认代理主机是 `127.0.0.1`；用 `--host` 修改。

## 安全与运行注意事项

- 不要在脚本中写入 OAuth 回调 URL、一次性 `code`、`state`、访问令牌、刷新令牌、订阅链接、凭据、本机用户名或特定机器的绝对路径。
- 脚本**不会**启动守护进程、安装软件包、修改防火墙规则、开放局域网访问或启用 TUN。它只检查现有代理，并维护当前用户 `~/.bashrc` 中的标记区块。
- 容器中经常没有 `/dev/net/tun`，这是正常的；Codex 使用 HTTP 代理不需要 TUN 设备或 `CAP_NET_ADMIN`。若要单独启用 TUN，必须由宿主机或容器运行时同时提供该设备和相应的网络管理能力。
- 代理监听端口及 SSH 转发端口应保持绑定到回环地址。不要将 Clash/Mihomo 代理端口暴露到公网或不可信的局域网。
- 认证域名连通性测试只能验证网络路由，不能保证账户资格、地区支持或 OAuth 登录一定成功。
- 如果代理运行在本地电脑上，SSH 反向转发必须在远程 VS Code Server 会话期间保持活动。
