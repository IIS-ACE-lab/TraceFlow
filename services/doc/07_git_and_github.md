# 07 · Git and GitHub

## 7.1 Clone
```bash
git clone https://github.com/IIS-ACE-lab/TraceFlow.git
cd TraceFlow
```

## 7.2 An SSH key for GitHub (to push your own fork)
Print your public key (create one with `ssh-keygen -t ed25519` if the file does not exist) and register it
under GitHub → Settings → SSH and GPG keys → New SSH key. The private key must be readable only by you:
`chmod 600 ~/.ssh/id_ed25519`.

```bash
cat ~/.ssh/id_ed25519.pub        # paste this into GitHub
ssh -T git@github.com            # checks the key: "Hi <you>! You've successfully authenticated"
```

## 7.3 Contributing a change: fork and pull request
1. On GitHub, **Fork** `IIS-ACE-lab/TraceFlow` into your account.
2. Point your clone at both:
   ```bash
   git remote rename origin upstream
   git remote add origin git@github.com:<you>/TraceFlow.git
   ```
3. Work on a branch, run the checks, push it to your fork:
   ```bash
   git switch -c <topic>
   bash services/side_channel_core/scripts/run_cicd.sh        # hidden-Unicode scan, unit tests, panel tests
   git push -u origin <topic>
   ```
4. On GitHub, open a pull request from `<you>:<topic>` to `IIS-ACE-lab/TraceFlow:main`. Run the checks first: `bash services/side_channel_core/scripts/run_cicd.sh` (hidden Unicode, unit tests, panel tests); it runs the same checks on it.

Guide [10](10_to_the_developers.md) lists what a change must keep (configuration keys, the run hash, the blueprint, the panel).

## 7.4 Keeping a fork current
```bash
git fetch upstream
git switch main
git merge --ff-only upstream/main
git push origin main
```

A branch of yours then moves onto it with `git rebase main` (on your own branch only, never on `main`).

## 7.5 What never goes into a commit
Credentials, datasets, third-party models and run outputs of your own studies. `.gitignore` keeps some out
(`secrets/`, `logs/`, hidden top-level folders), not all: check `git status` before every commit.
Datasets and released models are fetched from their authors and checked by SHA-256, never redistributed.
