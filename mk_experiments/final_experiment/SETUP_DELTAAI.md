# Setting up DeltaAI for the final experiment (copy-paste)

Each block is pasted as a whole. The heading says where it runs. Nothing needs editing.

## A. On your Mac (Terminal app): log in
```bash
ssh mkaur2@dtai-login.delta.ncsa.illinois.edu
```
Enter your password and approve Duo.

## B. On DeltaAI: remember this login node, then start tmux
```bash
hostname -f > ~/.final_login_node && echo "Login node: $(cat ~/.final_login_node)  <- write this down"
tmux new -s final
```
The screen clears: you're inside tmux now. Everything from here on is pasted inside tmux.

## C. Inside tmux: find your allocation and save it
```bash
OLD=$(ls -d /work/nvme/*/$USER/cot_scale 2>/dev/null | head -1)
ACCOUNT=$(echo "$OLD" | cut -d/ -f4)
echo "ACCOUNT=$ACCOUNT"
grep -q "export ACCOUNT=" ~/.bashrc || echo "export ACCOUNT=$ACCOUNT" >> ~/.bashrc
mkdir -p /work/nvme/$ACCOUNT/$USER/cot_final
accounts
```
`ACCOUNT=` should show a name such as `bxyz-dtai-gh`. If it's blank, the old folder is gone. In that case, read the
"Project" column in the `accounts` output and run `ACCOUNT=<that name>`, then paste block C again.

## D. Inside tmux: create the GitHub key
```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
[ -f ~/.ssh/gh_rcm ] || ssh-keygen -t ed25519 -f ~/.ssh/gh_rcm -N "" -C deltaai-rcm
[ -f ~/.ssh/config ] && cp ~/.ssh/config ~/.ssh/config.bak
echo 'Host github.com' > ~/.ssh/config
echo '  HostName ssh.github.com' >> ~/.ssh/config
echo '  Port 443' >> ~/.ssh/config
echo '  User git' >> ~/.ssh/config
echo '  IdentityFile ~/.ssh/gh_rcm' >> ~/.ssh/config
echo '  IdentitiesOnly yes' >> ~/.ssh/config
chmod 600 ~/.ssh/config
echo; echo "Copy the next line into GitHub:"; cat ~/.ssh/gh_rcm.pub
```

## E. In your browser: add the key to the repo
1. Open https://github.com/mehrkaur/reasoning_confidence_monitor/settings/keys/new
2. Title: `DeltaAI`
3. Key: paste the line printed at the end of block D (it starts with `ssh-ed25519`).
4. Tick **Allow write access**.
5. Click **Add key**.

## F. Inside tmux: test GitHub, set your git identity, clone
```bash
ssh -o StrictHostKeyChecking=accept-new -T git@github.com
git config --global user.name "mehrkaur"
git config --global user.email "mehrkaur23@gmail.com"
cd /work/nvme/$ACCOUNT/$USER
[ -d reasoning_confidence_monitor ] || git clone git@github.com:mehrkaur/reasoning_confidence_monitor.git
cd reasoning_confidence_monitor && git checkout mk_dev && git pull
ls mk_experiments/final_experiment
```
The first line should print `Hi mehrkaur/reasoning_confidence_monitor! You've successfully authenticated, but GitHub
does not provide shell access.` That message is the success case. The last line should list `BACKGROUND.md`,
`CLAUDE.md`, `notes_for_paper.md`, `reference_code.md` and `SETUP_DELTAAI.md`.

## G. Inside tmux: print your kickoff message, then start Claude
```bash
cd /work/nvme/$ACCOUNT/$USER/reasoning_confidence_monitor/mk_experiments/final_experiment
export PATH="$HOME/.local/bin:$PATH"
command -v claude >/dev/null || curl -fsSL https://claude.ai/install.sh | bash
echo; echo "===== COPY THIS AS YOUR FIRST MESSAGE TO CLAUDE ====="
echo "Read CLAUDE.md in this folder and follow it exactly, starting with section 0. My allocation is $ACCOUNT. Start time: $(date). The deadline is 24 hours after that. I am in tmux session 'final' on $(cat ~/.final_login_node). Check in with me only at the two check-ins in section 2; log everything else in DEV_LOG.md, and commit and push as you go."
echo "====================================================="
claude
```

Then, inside Claude:
1. If it asks you to log in, follow its prompt and use your usual Claude account, the one with Fable credits.
2. Type `/model` and choose **Opus**.
3. Press **Shift+Tab** until the bottom line shows a mode that runs without asking each time (auto mode, if it is
   offered).
4. Paste the kickoff message that was printed between the `=====` lines.

## H. Leave it running
Press `Ctrl-b`, release both keys, then press `d`. Claude keeps working. You can close the Terminal window.

## I. Coming back later
On your Mac:
```bash
ssh mkaur2@dtai-login.delta.ncsa.illinois.edu
```
Then on DeltaAI:
```bash
tmux attach -t final || ssh -t "$(cat ~/.final_login_node)" tmux attach -t final
```
The first part reattaches if you landed on the same login node. If you didn't, the second part hops to the right
one; it may ask for your password and Duo again.

## J. Checking progress without reattaching
On DeltaAI:
```bash
squeue -u $USER
tail -n 40 /work/nvme/$ACCOUNT/$USER/reasoning_confidence_monitor/mk_experiments/final_experiment/DEV_LOG.md
accounts
```
On your Mac, in the repo folder:
```bash
git pull && less mk_experiments/final_experiment/DEV_LOG.md
```
In `squeue`, `R` means running and `PD` means waiting to start. Press `q` to leave `less`.
