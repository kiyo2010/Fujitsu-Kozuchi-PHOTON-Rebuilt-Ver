# hpc_agent

> **α1.2.2:** HPC CLI supports mock and dry-run only. Live Slurm submission is disabled; external compute steps are planning notes, not verified setup instructions.

リサーチャー型エージェントが、外部 HPC（Slurm/SSH）上の数値シミュレーションを指揮制御します。
設計の全体像は [HPC-AGENT.md](../HPC-AGENT.md) を参照。

## Quick start（ローカル）

```sh
python -m hpc_agent run --backend mock --steps 5 --goal "minimize toy residual" \
  --history .photon/hpc_history.jsonl --output .photon/hpc_report.json
```

## 外部 HPC（dry-run 推奨）

```sh
cp configs/hpc.example.json configs/hpc.local.json
# host/user/identity を編集（秘密情報はリポジトリにコミットしない）
python -m hpc_agent run --config configs/hpc.local.json --dry-run
```

`slurm_ssh` は OpenSSH の `ssh`/`scp` とクラスタ側 `sbatch`/`squeue`/`scancel` を使います。

## ガードレール

- `max_jobs` / `max_concurrent_jobs` / `max_node_hours` / `max_walltime_minutes`
- テンプレート許可リスト
- 連続失敗で停止
- `--dry-run` で実投入なし

## PHOTON

`TrialHistory.summary()` が長い試行ログの圧縮テキストを返します。PHOTON-Adapter の memory に載せる前段として使えます。

### Optional mock-only experiments

The default mock solver, search policy, and numeric results do not change.
For a separate sequential experiment, select `"tuner_mode": "golden_section"`
and set `"guardrails": {"max_concurrent_jobs": 1}` in a JSON config. This mode
is limited to the local mock residual and requires a separate history path
per seed, bounds, and noise setting. It does not assume that the noisy
residual is unimodal. `"mock_noise": "splitmix64"` independently selects a
different deterministic mock noise distribution; results are not interchangeable
with the default noise for a paired comparison. Neither setting enables live
Slurm submission.
