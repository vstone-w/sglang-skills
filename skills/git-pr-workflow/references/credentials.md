# 凭据与密钥：SSH 优先，令牌其次

## 什么操作需要什么

| 操作 | 用什么 | 原因 |
| --- | --- | --- |
| clone、fetch、push、`git ls-remote` | SSH key | 一把 key 对应 GitHub 上的一个账号，权限跟着账号走，本地不需要保存任何令牌 |
| `gh` 命令、REST API（开 PR、评论、读 CI 状态） | 令牌：`gh` 登录后自己保管，或 PAT | SSH key 不能用于 GitHub 的 API |
| 网页上的比较链接开 PR | 浏览器里已登录的会话 | 不需要本地任何密钥 |

## 第一步：查本机的 SSH key

```bash
ls -la ~/.ssh                               # 有没有 id_ed25519、id_rsa 之类的私钥和对应的 .pub
ssh-keygen -lf ~/.ssh/id_ed25519.pub        # 指纹和注释；公钥信息，可以安全地展示
ssh -T -o BatchMode=yes git@github.com      # 认证测试，不会弹出任何提示
```

`ssh -T` 的退出码恒为 1，以回显为准：

- `Hi <用户名>! You've successfully authenticated`：可用。确认这个用户名对目标仓库有权限。
- `Permission denied (publickey)`：本机有 key，但没有登记到 GitHub，或登记在别的账号下。把公钥文件的内容（`.pub` 文件可以公开）和指纹给用户，请用户在 GitHub 的 Settings → SSH and GPG keys 里添加。
- 本机没有任何 key：请用户生成并登记，等用户完成后再继续。给用户的命令：

```bash
ssh-keygen -t ed25519 -C "<邮箱>"     # 默认写到 ~/.ssh/id_ed25519；询问口令时按需设置
cat ~/.ssh/id_ed25519.pub            # 把这一行公钥添加到 GitHub → Settings → SSH and GPG keys
ssh -T git@github.com                # 验证
```

不要替用户生成私钥，也不要让用户把私钥内容贴进对话。私钥设了口令时，交给 ssh-agent 记住口令：

```bash
eval "$(ssh-agent -s)" && ssh-add ~/.ssh/id_ed25519
```

`known_hosts` 里还没有 github.com 时，第一次连接会要求确认主机指纹。先与 GitHub 公布的指纹核对再接受，指纹列表在 [GitHub 的 SSH 主机密钥指纹页](https://docs.github.com/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints)。

## 第二步：让克隆走 SSH

新克隆直接用 SSH 地址。已有的克隆是 HTTPS 时切换远端，然后用一次读取验证：

```bash
git remote -v
git remote set-url origin git@github.com:<owner>/<repo>.git
GIT_SSH_COMMAND="ssh -o BatchMode=yes" git ls-remote origin HEAD   # 不提示输入密码即成功
```

一台机器上有两个 GitHub 账号时，在 `~/.ssh/config` 里按账号指定 key，并在克隆地址里使用对应的 `Host` 别名：

```text
Host github.com
  HostName github.com
  User git
  IdentityFile ~/.ssh/id_ed25519_personal
  IdentitiesOnly yes

Host github-work
  HostName github.com
  User git
  IdentityFile ~/.ssh/id_ed25519_work
  IdentitiesOnly yes
```

工作账号的克隆地址相应写成 `git@github-work:<owner>/<repo>.git`。

## 第三步：需要令牌时，先查本地

只有 `gh` 和 REST API 需要令牌。按这个顺序找，找到就不再向用户要：

```bash
gh auth status                                                    # gh 已登录：最省事，gh 自己保管令牌
printf 'protocol=https\nhost=github.com\n\n' | GCM_INTERACTIVE=never git credential fill | grep '^username='   # Git 凭据管理器里的账号
[ -n "$GH_TOKEN" ] && echo "GH_TOKEN 已设置"                      # 环境变量
```

`git credential fill` 的输出里包含令牌本身，必须用 `grep '^username='` 或 `awk` 只取出需要的那一部分，不要整段打印。判断令牌类型只看前缀：`gho_` 是 GitHub 授权登录产生的 OAuth 令牌（Git Credential Manager 的浏览器登录得到的就是这种），`ghp_` 是 classic PAT，`github_pat_` 是 fine-grained PAT。

本地什么都没有时，请用户二选一。令牌放在哪里由用户决定：

- 安装 `gh`（Windows：`winget install --id GitHub.cli`；macOS：`brew install gh`），执行一次 `gh auth login`，在浏览器里完成授权。之后开 PR 就是 `gh pr create`。
- 不装任何东西：推送后打开比较链接，在网页上创建 PR。

## 用本地已存的令牌调 REST API

只在用户同意使用本地令牌时走这条路。令牌从凭据管理器经管道直接交给 curl，不经过变量、文件和输出：

```bash
printf 'protocol=https\nhost=github.com\n\n' \
  | GCM_INTERACTIVE=never GCM_GUI_PROMPT=false GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null \
  | sed -n 's/^password=\(.*\)$/header = "Authorization: Bearer \1"/p' \
  | curl -sS -K - -X POST \
      -H "Accept: application/vnd.github+json" -H "X-GitHub-Api-Version: 2022-11-28" \
      -H "Content-Type: application/json; charset=utf-8" \
      --data-binary @pr-payload.json \
      https://api.github.com/repos/<owner>/<repo>/pulls
```

`pr-payload.json` 里是 `title`、`head`、`base`、`body` 四个字段，用 `json.dumps` 生成，避免手工转义。发出前先查同一个 head 有没有已打开的 PR，避免重复创建。这条管道在 Git Bash 下验证过；换到别的 shell 时先确认 `git credential fill` 不会弹窗。

## 红线

- 不打印、不写入文件、不提交、不写进日志：私钥、令牌、口令、`.pem`、`.env`、`credentials.json`。
- 不替用户生成私钥；需要用户操作时只给命令。公钥（`.pub`）和指纹可以展示。
- `git status` 里出现 `id_rsa`、`.env`、`*.pem`、令牌文件时立即停止，先把它们移出改动范围。pre-commit 的 `detect-private-key` 只认得一部分私钥格式，代替不了这一步人工检查。
