# Setting up DeltaAI for the final experiment (for the user)

Run these yourself in your Mac's Terminal app. Your login uses Duo, so don't run them through Claude Code on the Mac.

## 1. Log in and start tmux
tmux keeps Claude running on the login node when your SSH connection drops or your laptop sleeps.

```bash
ssh <netid>@dtai-login.delta.ncsa.illinois.edu     # the address you used last time; password + Duo
hostname                                         # note this, e.g. gh-login02. tmux sessions live on ONE login node
tmux new -s final                                # start a session named "final"
```

You are now inside tmux. Everything below runs inside it.

- **Leave it running:** press `Ctrl-b`, release, then press `d`. This detaches; Claude keeps working.
- **Come back later:**
  ```bash
  ssh <netid>@<that hostname>.delta.ncsa.illinois.edu   # the SAME login node as before
  tmux attach -t final
  ```
  If you land on a different login node, `tmux ls` shows nothing. Exit and ssh to the right one by name.
- **List sessions:** `tmux ls`. **Scroll inside tmux:** `Ctrl-b` then `[`, use the arrow keys, and press `q` to leave.

## 2. Find your allocation and work folder
```bash
accounts                         # the "Project" column is your allocation name, e.g. bxyz-dtai-gh; also shows SUs left
ACCOUNT=<that name>
ls /work/nvme/$ACCOUNT/$USER/     # the last run's cot_scale/ folder should be here
quota                            # disk quotas; note free space on /work/nvme
mkdir -p /work/nvme/$ACCOUNT/$USER/cot_final
```

## 3. Connect DeltaAI to GitHub (lets it clone and push)
The repo is private, so DeltaAI needs a key. Use a **deploy key**. It works only for this one repo, which is safer on
a shared cluster than a key for your whole GitHub account.

```bash
ssh-keygen -t ed25519 -f ~/.ssh/gh_rcm -N "" -C "deltaai-rcm"   # no passphrase, so Claude can push unattended
cat ~/.ssh/gh_rcm.pub                                          # copy this line
```

1. On GitHub, open the repo `mehrkaur/reasoning_confidence_monitor`, then **Settings → Deploy keys → Add deploy
   key**.
2. Paste the line, name it "DeltaAI", tick **Allow write access**, and save.

Then tell SSH to use that key for GitHub:
```bash
cat >> ~/.ssh/config <<'EOF'
Host github.com
  HostName github.com
  User git
  IdentityFile ~/.ssh/gh_rcm
  IdentitiesOnly yes
EOF
chmod 600 ~/.ssh/config
ssh -T git@github.com            # expect: "Hi mehrkaur/reasoning_confidence_monitor! You've successfully authenticated..."
```

**If that times out** (some clusters block port 22 going out), use GitHub's port-443 route instead. Edit
`~/.ssh/config` so the block reads `HostName ssh.github.com` plus a new line `Port 443`. Then run `ssh -T
git@github.com` again.

Set your git identity (the same name and email as on your Mac):
```bash
git config --global user.name "mehrkaur"
git config --global user.email "<the email you use for GitHub>"
```

## 4. Clone the repo
```bash
cd /work/nvme/$ACCOUNT/$USER
git clone git@github.com:mehrkaur/reasoning_confidence_monitor.git
cd reasoning_confidence_monitor
git checkout mk_dev
ls mk_experiments/final_experiment/     # should list CLAUDE.md, BACKGROUND.md, notes_for_paper.md, reference_code.md, SETUP_DELTAAI.md
```

## 5. Start Claude
```bash
cd /work/nvme/$ACCOUNT/$USER/reasoning_confidence_monitor/mk_experiments/final_experiment
claude
```

- **Model:** run `/model` and choose Opus for the main session. Fable is used only inside the subagents CLAUDE.md
  names.
- **Permissions:** the session needs to run long stretches on its own. Pick a permission mode that lets it edit files
  and run commands without asking each time (Shift+Tab cycles the modes).

Then paste this as your first message:

> Read `CLAUDE.md` in this folder and follow it exactly, starting with section 0. My allocation is `<ACCOUNT>` and the
> start time is now (`date`). The deadline is 24 hours from now. I'm in tmux on `<hostname>`. Check in with me only at
> the two check-ins in section 2. Log everything else in `DEV_LOG.md`, and commit and push as you go.

Detach with `Ctrl-b d` whenever you like.

## 6. Checking on it later
- **Claude's view:** reattach (section 1) and read its last message, or `less DEV_LOG.md`.
- **Jobs:** `squeue -u $USER` (state R = running, PD = waiting), and `tail -f logs/<jobname>_<jobid>.out` to watch a
  log (Ctrl-C stops watching, not the job).
- **SUs:** `accounts`.
- **From your Mac:** `git pull` in the repo. Claude pushes `DEV_LOG.md`, notes and results as it goes.
