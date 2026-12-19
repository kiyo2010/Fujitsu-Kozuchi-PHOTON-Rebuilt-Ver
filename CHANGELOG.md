# Changelog / 更新履歴 / 更新日志

## α1.4.3 — 2026-12-19

- [PR #96](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/96) (adapted / 一部を調整して収録 / 调整后部分纳入): CPU Torch MTP calibration can optionally evaluate cross-entropy and forward KL in vocabulary tiles with `--mtp-vocab-chunk-size`. The dense objective, teacher cache and default path are preserved; approximate gradient filtering is excluded. / CPU版PyTorchのMTP校正で、`--mtp-vocab-chunk-size` によりクロスエントロピーと順方向KLを語彙ごとに分割計算できます。目的関数、教師キャッシュ、既定経路は維持し、近似的な勾配省略は含めていません。 / CPU PyTorch 的 MTP 校准可以通过 `--mtp-vocab-chunk-size` 分块计算交叉熵和正向 KL；保留原目标、教师缓存和默认路径，不纳入近似梯度筛除。
- [PR #122](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/122) (adapted / 一部を調整して収録 / 调整后部分纳入): Add a read-only [Roofline and C++ source diagnostic](docs/roofline-auditor.md). It reports modeled traffic and lexical loop hints, not measured performance or heap allocations. / 読取専用の[Roofline・C++ソース診断](docs/roofline-auditor.md)を追加しました。理想化したデータ転送量とループ内の字句上の手がかりを出力し、実測性能やメモリ確保は判定しません。 / 添加只读的 [Roofline 与 C++ 源码诊断](docs/roofline-auditor.md)，输出理论流量与循环中的词法提示，不测量性能或实际堆分配。

The paper’s hierarchy, context positions and causal masks are unchanged. The original PR branches were not included as-is. / 階層・文脈位置・因果マスクは変更していません。元PRをそのまま取り込んだものではありません。 / 层级、上下文位置和因果掩码不变，未直接并入原 PR 分支。

## α1.4.2 — 2026-12-19

- [PR #57](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/57) (partial / 一部 / 部分): Add an opt-in bounded CPU cache for frozen teacher logits in ICAE training. `--teacher-cache-mb` is off by default and preserves the logits' original dtype. / ICAE学習で凍結した教師モデルのロジットを保持する上限付きCPUキャッシュ `--teacher-cache-mb` を追加（既定OFF、元のデータ型を維持）。 / 为 ICAE 训练增加有容量上限的可选 CPU 教师 logits 缓存 `--teacher-cache-mb`，默认关闭并保留原数据类型。
- [PR #61](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/61) (partial / 一部 / 部分): Add opt-in ICAE encoder gradient checkpointing for soft-prompt training. Default training and inference are unchanged; the encoder preserves its LoRA state during backward recomputation. / ICAEのsoft-prompt学習に既定OFFの勾配チェックポイントを追加。再計算時にLoRAの状態を保持し、既定の学習・推論は変更しません。 / 为 ICAE 软提示训练添加默认关闭的梯度检查点。反向重算保持编码器的 LoRA 状态，不改变默认训练及推理。
- [PR #85](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/85) (adapted / 調整して取り込み / 经调整): `chat --teal-threshold` is an experimental, uniform activation threshold for learned HierGen, off by default. It preserves the original accumulation order for the selected up-projection channels. Positive thresholds can change responses; no speed or quality gain is claimed. / 学習済みHierGenに試験用の一律閾値 `chat --teal-threshold` を追加（既定OFF）。選択した上向き射影のチャネルは元の加算順で処理します。正の閾値では回答が変わり得ます。高速化・精度向上は未確認です。 / 新增试验选项 `chat --teal-threshold`，对已训练的 HierGen 使用统一激活阈值（默认关闭）。选定的上投影通道按原累加顺序计算。正阈值可能改变回答；未确认速度或质量提升。

- [PR #44](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/44) (partial / 一部 / 部分): Reuse the tokenizer for native calibration and automatic corpus sizing. / ネイティブ校正と自動コーパスのサイズ調整でトークナイザーを再利用。 / 原生校准与自动语料规模调整复用分词器。
- [PR #48](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/48) (partial / 一部 / 部分): Preserve fact lines when loading adapter JSONL records. / Adapter用JSONLの読み込み時に根拠行を保持。 / 读取 Adapter JSONL 时保留事实行。
- [PR #49](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/49) (partial / 一部 / 部分): Share the existing bundle fingerprint offsets without changing which bytes are checked. / 既存のバンドル指紋の照合範囲を変えず、オフセット計算を共通化。 / 复用现有捆绑包指纹的偏移计算，保持校验字节范围不变。
- [PR #50](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/50) (partial / 一部 / 部分): Read trial history incrementally without changing trial ranking or SSH behavior. / 試行履歴を逐次読み込み。試行の順位付けとSSH動作は変更なし。 / 逐行读取试验历史，保持试验排名和 SSH 行为不变。
- [PR #62](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/62) (partial / 一部 / 部分): Harden bundle and sidecar publication against accidental overwrite and retain original errors on pipe closure. / バンドルとサイドカーの書き込み時に意図しない上書きを防ぎ、パイプ終了時の元のエラーを保持。 / 防止写入捆绑包及 sidecar 时意外覆盖，并保留管道关闭时的原始错误。

### Cumulative integration / 累積統合 / 累计集成

This scope tracks 40 integration targets and two comparisons. It includes at least part of 33 of the 40 targets, including eight with portions already in the original α1.4.2 prerelease. The entries below describe only the new or expanded scope. Original PR features and GPU paths not listed as supported remain unverified. / 統合対象40件と比較専用2件を分けています。40件中33件は少なくとも一部を収録し、そのうち8件は最初のα1.4.2にも一部ありました。以下は新規または拡張した範囲だけです。各元PRの残りや、対応を明示していないGPU経路は未検証です。 / 将40项集成目标与两项仅比较项目分开。40项中至少部分纳入33项，其中8项在原始 α1.4.2 预发布中已有部分内容。下文仅列出新增或扩展范围，原 PR 其余功能及未明确支持的 GPU 路径仍待验证。

- [PR #44](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/44) (additional adapted portion / 追加した一部 / 补充调整部分): Compatible native scanning, optional streaming/pipeline, and deferral refinements. / 既存動作を保つネイティブ走査、任意の逐次処理・パイプライン、初期処理の遅延。 / 兼容既有行为的原生扫描、可选流式处理与流水线及延迟初始处理。
- [PR #46](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/46) (adapted scope / 調整した範囲 / 调整范围): Keep the causal response boundary in compatible adapter training. / 互換アダプター学習で回答の因果境界を維持。 / 在兼容适配器训练中保留响应因果边界。
- [PR #47](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/47) (adapted scope / 調整した範囲 / 调整范围): Include compatible adapter retrofit code; separate device coverage is still required. / 互換アダプター後付けコードを収録、別途デバイスの検証が必要。 / 纳入兼容适配器改装代码，仍需专门验证设备路径。
- [PR #48](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/48) (additional adapted portion / 追加した一部 / 补充调整部分): Compatible adapter dimension options and preserved evidence lines. / アダプター寸法を選べるようにし根拠行を保持。 / 提供兼容的适配器维度选项并保留证据行。
- [PR #49](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/49) (additional adapted portion / 追加した一部 / 补充调整部分): Bounded cache receipts and optional parallel package I/O. / 上限付きキャッシュ照合情報と任意の並列入出力。 / 有上限的缓存校验记录与可选并行文件读写。
- [PR #50](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/50) (additional adapted portion / 追加した一部 / 补充调整部分): Optional sweep sampling with a fixed CPU simulation; existing scheduler defaults retained. / 固定CPU模擬で検証した任意の探索方式、既定スケジューラーは維持。 / 在固定 CPU 模拟中验证的可选扫描方法，保留原调度默认值。
- [PR #52](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/52) (adapted scope / 調整した範囲 / 调整范围): Stage the compatible training changes; dual-GPU behavior is unverified. / 互換性を確認した学習変更を収録、2 GPU動作は未検証。 / 纳入兼容训练改动，尚未验证双 GPU 运行。
- [PR #53](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/53) (adapted scope / 調整した範囲 / 调整范围): Optional native calibration selection, coreset, and bias optimization. / 任意のネイティブ校正選択、コアセット、バイアス最適化。 / 可选的原生校准选择、核心子集和偏置优化。
- [PR #55](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/55) (adapted scope / 調整した範囲 / 调整范围): Compatible adapter training fixes, distinct from checkpoint-only #61. / #61の勾配チェックポイントとは別の互換アダプター学習修正。 / 区别于 #61 检查点的兼容适配器训练修复。
- [PR #56](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/56) (adapted scope / 調整した範囲 / 调整范围): Optionally delay coarse context allocation until the first necessary rollover. / 任意で最初に必要になるまで粗粒度コンテキストを割り当てない。 / 可选地推迟粗粒度上下文分配，直至首次需要滚动。
- [PR #57](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/57) (additional adapted portion / 追加した一部 / 补充调整部分): Stream calibration tokenization optionally, preserving the exact teacher-logit cache. / 正確な教師ロジットキャッシュを維持し、校正のトークン化を任意で逐次化。 / 保留精确的教师 logits 缓存，并提供可选流式校准分词。
- [PR #58](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/58) (adapted scope / 調整した範囲 / 调整范围): Compatible job orchestration tooling with mock/offline verification. / モック・オフラインで検証した互換ジョブ管理ツール。 / 通过模拟及离线验证的兼容作业管理工具。
- [PR #59](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/59) (adapted scope / 調整した範囲 / 调整范围): Keep compatible worker/cache and calibration paths alongside #53. / #53と共存できるワーカー・キャッシュ・校正経路。 / 保留与 #53 共存的运行进程、缓存及校准路径。
- [PR #60](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/60) (adapted scope / 調整した範囲 / 调整范围): Optional bounded hybrid archive record ranking, not speculative tree decoding. / 任意の上限付きアーカイブ記録のハイブリッド順位付け、投機木は含まない。 / 可选的有界混合归档记录排序，不含投机解码树。
- [PR #61](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/61) (additional adapted portion / 追加した一部 / 补充调整部分): Optional adapter dimensions and safe merging in addition to existing checkpointing. / 既存勾配チェックポイントに加え、任意の次元設定と安全なアダプター統合。 / 在已有检查点基础上，加入可选维度配置与安全适配器合并。
- [PR #62](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/62) (additional adapted portion / 追加した一部 / 补充调整部分): Preserve verified native MTP paths and compatible safety checks. / 検証済みのネイティブMTP経路と互換安全チェックを維持。 / 保留已验证的原生 MTP 路径及兼容安全检查。
- [PR #64](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/64) (adapted scope / 調整した範囲 / 调整范围): Optional within-chunk masked Perceiver adapter, not the proposed native retrieval path. / 任意のチャンク内マスク付きPerceiverアダプター、提案のネイティブ検索は含まない。 / 可选块内掩码 Perceiver 适配器，不含提议的原生检索路径。
- [PR #65](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/65) (adapted scope / 調整した範囲 / 调整范围): Optional contiguous local latent-prefix buffer, without ISA or throughput claims. / 局所潜在プレフィルを任意で連続格納、特定SIMD・速度向上の主張なし。 / 可选的连续局部隐向量前缀缓冲区，不声明 SIMD 或吞吐提升。
- [PR #67](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/67) (adapted scope / 調整した範囲 / 调整范围): Optional greedy suffix drafts with the existing exact target verifier. / 既存の正確な対象モデル照合を使う任意の貪欲接尾辞ドラフト。 / 使用既有精确目标验证的可选贪婪后缀草稿。
- [PR #68](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/68) (adapted scope / 調整した範囲 / 调整范围): Optional LoRA+ and linear teacher interpolation, not full adaptive distillation. / 任意のLoRA+と教師分布への線形補間、適応蒸留全体ではない。 / 可选 LoRA+ 及线性教师分布插值，不含完整自适应蒸馏。
- [PR #69](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/69) (adapted scope / 調整した範囲 / 调整范围): Optional exact partial top-p for compatible native stochastic MTP. / 対応するネイティブ確率的MTPに任意の厳密な部分top-p。 / 为兼容的原生随机 MTP 提供可选精确部分 top-p。
- [PR #71](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/71) (adapted scope / 調整した範囲 / 调整范围): Optional same-trajectory skew objective, not full contrastive DistiLLM-2. / 同じ回答列上の任意skew損失、対照型DistiLLM-2全体ではない。 / 可选同轨迹 skew 损失，不含完整对比式 DistiLLM-2。
- [PR #76](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/76) (adapted scope / 調整した範囲 / 调整范围): Optional teacher top-k plus exact total tail mass for ICAE. / ICAE向けに任意の教師top-kと裾の合計確率の厳密保持。 / 为 ICAE 提供可选教师 top-k 及精确尾部总概率。
- [PR #78](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/78) (adapted scope / 調整した範囲 / 调整范围): Optional limit on native HierGen coarse prefill rows per call. / ネイティブHierGenの粗粒度プレフィルを任意で実行ごとに行数制限。 / 可选限制原生 HierGen 每次粗粒度预填充行数。
- [PR #79](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/79) (adapted scope / 調整した範囲 / 调整范围): Optional equal-length batching for greedy soft-prompt evaluation. / soft-prompt貪欲評価に任意の同一長バッチ。 / 为软提示贪婪评估提供可选同长度批处理。
- [PR #80](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/80) (adapted scope / 調整した範囲 / 调整范围): Optional exact F16 storage for compatible matrices; F32 arithmetic retained. / 厳密に変換できる行列のみ任意でF16格納、演算はF32を維持。 / 可选以 F16 无损存储兼容矩阵，计算保持 F32。
- [PR #81](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/81) (adapted scope / 調整した範囲 / 调整范围): Reuse compatible CPU build artifacts and inspect packages without unpacking. / 互換CPUビルド成果物の再利用と、展開しないパッケージ検査。 / 复用兼容 CPU 构建产物，无需解包即可检查软件包。
- [PR #82](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/82) (adapted scope / 調整した範囲 / 调整范围): Optional native constrained greedy decoding; no broader grammar guarantee. / 任意の制約付きネイティブ貪欲デコード、広い文法の保証なし。 / 可选原生受约束贪婪解码，不保证更广泛语法。
- [PR #83](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/83) (adapted scope / 調整した範囲 / 调整范围): Optional second sibling in same-parent stochastic MTP, not a full Sequoia tree or TriForce. / 確率的MTPで同じ親の第2候補を任意に照合、Sequoia全体・TriForceは含まない。 / 随机 MTP 可选同父第二候选验证，不含完整 Sequoia 树和 TriForce。
- [PR #84](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/84) (adapted scope / 調整した範囲 / 调整范围): Optional offline merge tools and bounded CPU-only Sinkhorn ICAE training; gain not established. / 任意のオフライン統合ツールとCPU限定の上限付きSinkhorn ICAE学習、向上未確認。 / 可选离线合并工具及受限的 CPU Sinkhorn ICAE 训练，未确认收益。
- [PR #86](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/86) (adapted scope / 調整した範囲 / 调整范围): Optional optimizer routes for supported training configurations. / 対応する学習設定で任意の最適化器経路。 / 为受支持训练配置提供可选优化器路径。
- [PR #87](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/87) (adapted scope / 調整した範囲 / 调整范围): Optional shared response log-softmax for CPU Torch calibration only; native RMS and online-softmax changes excluded. / CPU PyTorch校正でresponse log-softmaxを任意に共用、ネイティブRMS・online softmaxは除外。 / CPU PyTorch 校准可选复用响应 log-softmax，不含原生 RMS 与在线 softmax 变更。

Not integrated: #63, #70, #72, #73, #74, #77, and #88. #45 and #75 were tested separately only and are not included. Their isolated tests do not demonstrate end-to-end parity. The cumulative changes do not establish faster inference or improved long-context reading. / #63、#70、#72、#73、#74、#77、#88は未収録。#45と#75は個別の比較試験のみで、収録していません。個別試験だけではエンジン全体の同等性は確認できません。推論の高速化や長文読解力の改善を示すものではありません。 / #63、#70、#72、#73、#74、#77、#88 尚未集成。#45 和 #75 仅单独比较测试，未纳入。独立测试不代表端到端等价。累计变更并未确立推理提速或长文阅读改进。

## α1.4.1 — 2026-12-14

- [PR #29](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/29): Audit native calibration with the serving prefix policy. / 運用時のプレフィル条件でネイティブ校正を検証。 / 按服务端前缀策略验证原生校准。
- [PR #34](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/34): Add warm-cache receipts and opt-in full verification. / 展開済みキャッシュの軽量確認と任意の全量照合。 / 增加缓存快速校验及可选全量验证。
- [PR #35](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/35): Optimize native C++ inference paths. / C++推論の処理を最適化。 / 优化 C++ 推理路径。
- [PR #36](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/36): Reduce redundant calculations in ICAE and MTP training. / ICAE・MTP学習の重複計算を削減。 / 减少 ICAE 和 MTP 训练中的重复计算。
- [PR #37](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/37): Add optional SiLU and multi-head salience pooling. / SiLUと複数ヘッドの集約を任意で追加。 / 增加可选的 SiLU 和多头显著性汇聚。
- [PR #38](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/38): Cache and deduplicate adapter evaluation and training. / Adapter評価・学習の再計算を削減。 / 减少 Adapter 评估与训练中的重复计算。
- [PR #39](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/39): Cache MTP projection and expose backend-gated row splitting. / MTP投影を再利用し、対応バックエンド向けrow分割を追加。 / 复用 MTP 投影，并为兼容后端提供行切分。
- [PR #40](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/40): Optimize PromptRecall and add optional Q8 KV in HierGen. / PromptRecallを最適化し、HierGenに任意のQ8 KVを追加。 / 优化 PromptRecall，在 HierGen 中加入可选 Q8 KV。

- The pinned CUDA backend does not provide row splitting; use layer or none. Q8 KV and grouped final-token prefill are opt-in and can change answers. / 現行固定CUDAバックエンドはrow分割非対応です。layerまたはnoneを使用してください。Q8 KVと末尾トークンの一括処理は任意で、回答が変わることがあります。 / 当前固定的 CUDA 后端不支持行切分，请使用 layer 或 none。Q8 KV 和末尾 token 批处理均为可选功能，可能改变回答。

- The separate experimental row backend passed an Inkling2-mini smoke test (RTX 5090 + RTX 3060); both GPUs executed nonempty rows. No throughput or accuracy gain was measured. / 別ビルドの実験的rowバックエンドでInkling2-miniの2 GPU基本動作を確認（RTX 5090＋RTX 3060）。速度・精度向上は未測定。 / 单独构建的实验性行切分后端通过双 GPU 基本验证，未测量速度或准确率提升。

## α1.4 — 2026-12-11

- 通常CLIに試験用の `chat --header-first` を追加。既定動作と原文検索は維持し、条件を満たすチャットのユーザーロールヘッダを学習済み潜在行の前に置きます。 / Add experimental `chat --header-first`. Preserve the default behavior and built-in reader. For eligible chat prompts, prefill the user role header before the learned prefix. / 新增试验选项 `chat --header-first`。保留默认行为及内置检索，在符合条件时将用户角色标头放在已训练的潜在前缀之前。
- タスクヘッダと原文復元範囲を固定した研究ワーカーの1問再現を追加。 / Include a one-case replay of the research worker with frozen task and readback ranges. / 提供冻结任务标头及原文恢复范围的研究 worker 单题复现。

## α1.3 — 2026-12-10

- [PR #30](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/30) 見出し末尾の only を考慮し、復元トークン数・バイト数を増やさず除外を反映。 / Honor terminal «only» in selected headings without increasing recall tokens or bytes. / 处理标题末尾的 only，并保持恢复的 token 数和字节数不增加。
- [PR #31](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/31) 句読点と末尾改行が同一トークンのときも、上限内の指示を保持。 / Preserve bounded instructions when punctuation and the final newline share a token. / 标点与末尾换行合为同一 token 时，在原预算内保留指令。
- [PR #32](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/32) 圧縮境界をまたぐ記録だけを連結し、除外判定を維持。 / Bridge only archived records that cross the cutoff, retaining record exclusions. / 仅桥接跨越截断边界的记录，并保留排除判断。
- [PR #33](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/33) 構造化された参照IDの識別子境界を確認し、部分一致による誤認を防止。 / Match structured reference IDs at full identifier boundaries. / 在完整标识符边界匹配结构化引用 ID，避免子串误匹配。

- [PR #27](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/27) HierGenの厳格なC++17ビルド互換性を修正。推論アルゴリズムは変更なし。 / Fixed strict C++17 build compatibility in HierGen. The inference algorithm is unchanged. / 修复 HierGen 在严格 C++17 模式下的构建兼容性，推理算法不变。

## α1.2.2 — 2026-12-09

- [PR #26](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/26) PHOTON-Adapterの実験とHPCの模擬実行・ドライランを追加。既存の `.photon` 変換・校正・推論は変更なし。実SlurmはCLIでは無効。長文読解の改善とAdapterのInkling対応は未確認。 / Added separate PHOTON-Adapter experiments and HPC mock/dry-run tooling. Existing `.photon` conversion, calibration, and inference are unchanged. Live Slurm is disabled in the CLI; long-context gains and Inkling adapter support are unverified. / 新增独立的 PHOTON-Adapter 实验及 HPC 模拟和试运行工具。现有 `.photon` 转换、校准和推理不变。CLI 禁用实际 Slurm 提交；尚未验证长文本阅读改进及 Adapter 对 Inkling 的支持。

- [PR #25](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/25) オプションのPyTorch MTP校正で、次トークンの学習サンプルを一括生成し、Pythonループを削減。推論処理は変更なし。Inklingでの校正全体とGPUでの効果は未検証。 / Vectorized next-token sample packing for optional PyTorch MTP calibration. Inference is unchanged. End-to-end Inkling calibration and GPU performance remain unverified. / 对可选 PyTorch MTP 校准的后续 token 训练样本打包进行向量化。推理流程不变；尚未验证 Inkling 端到端校准及 GPU 性能。

- [PR #23](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/23) Linux ARM64のNVIDIA GB10（DGX Spark相当）向けに `121a-real` のビルド指定を追記。投稿者が公開Inklingサンプルの起動と短文生成を確認。長文・速度・精度は未検証。 / Documented the `121a-real` build setting for NVIDIA GB10 (DGX Spark class) on Linux ARM64. The contributor verified startup and short generation with the public Inkling sample; long-context behavior, speed, and accuracy were not tested. / 补充了 Linux ARM64 上 NVIDIA GB10（DGX Spark 同级）的 `121a-real` 构建选项。贡献者验证了公开 Inkling 示例的启动及短文本生成；尚未验证长上下文、速度或准确率。

## α1.2.1 — 2026-12-08

- [PR #22](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/22) オプションのPyTorch MTP校正で、語彙全体への投影前に有効な位置だけを選び、一時メモリを削減。合成CPUテストでピークRAMが約14%減り、同一のQwen2.5-0.5Bから変換した .photon は前後で完全一致。実モデル変換全体のRAMとCUDAのVRAM削減率は未検証。 / Reduced temporary memory in optional PyTorch MTP calibration by selecting valid positions before vocabulary projection. Synthetic CPU tests used about 14% less peak RAM, and Qwen2.5-0.5B produced byte-identical .photon files. End-to-end conversion RAM and CUDA VRAM savings are unverified. / 在可选的 PyTorch MTP 校准中，于词表投影前筛选有效位置以减少临时内存。合成 CPU 测试的峰值内存降低约 14%，Qwen2.5-0.5B 转换前后方案生成的 .photon 文件逐字节一致。尚未验证实际模型端到端转换内存及 CUDA 显存降幅。

## α1.2 — 2026-12-08

- **日本語:** Gemma 4のユーザー区切りを認識し、圧縮後に質問と指示を復元できるよう修正。GGUFのチャットテンプレートからユーザー本文の範囲を確実に特定できる場合だけ、その情報を推論エンジンに渡します。曖昧な場合は従来の処理に戻り、Inklingの処理経路は変えていません。CPUでの数値抽出はGemma 4 E2B・E4Bともに0/3→3/3。長文読解全般への効果は未検証です。
- **English:** Recognize Gemma 4 user-turn delimiters and restore questions and instructions after compression. Pass the user content span to the inference engine only when it can be identified reliably from the GGUF chat template. Otherwise, keep the previous behavior; the Inkling path is unchanged. In a CPU numeric-extraction check, Gemma 4 E2B and E4B each improved from 0/3 to 3/3. General long-context reading remains unverified.
- **简体中文:** 识别 Gemma 4 的用户轮次边界，在压缩后恢复问题与指令。仅在能从 GGUF 聊天模板可靠确定用户正文范围时将其传给推理引擎，否则沿用原有处理；Inkling 路径不变。CPU 数值提取测试中，Gemma 4 E2B 和 E4B 均从 0/3 提升至 3/3。尚未验证通用长文本阅读效果。

- [PR #18](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/18) 非Inklingモデルの圧縮後の読解を改善。未学習の潜在情報を渡さず、検索結果と質問・指示を復元する処理を修正。投稿者がQwen2.5-1.5Bで確認。 / Improved compressed-prompt reading on non-Inkling models by skipping untrained latent prefixes and restoring evidence and instructions. Verified by the contributor on Qwen2.5-1.5B. / 改进非 Inkling 模型压缩后的阅读，跳过未训练的潜在前缀，并恢复证据与指令。贡献者已在 Qwen2.5-1.5B 上验证。
- [PR #19](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/19) M-RoPEの直接埋め込みに渡すテキスト位置を修正し、互換性の回帰テストを追加。 / Fixed text positions for direct M-RoPE embeddings and added a compatibility regression test. / 修正 M-RoPE 直接嵌入的文本位置，并添加兼容性回归测试。

- [PR #17](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/17) Windows向けCUDAビルドを追加。投稿者がWindows 11 ARM64（RTX Spark）で確認。Windows x64は未検証。 / Added Windows CUDA builds. Tested by the contributor on Windows 11 ARM64 (RTX Spark); Windows x64 is unverified. / 新增 Windows CUDA 构建。贡献者已在 Windows 11 ARM64（RTX Spark）上验证；Windows x64 尚未验证。

- [PR #11](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/11) CUDAの複数GPUへの層配置とデバイス一覧を追加。 / Added CUDA multi-GPU layer placement and device listing. / 新增 CUDA 多 GPU 分层分配和设备列表。
  - Linuxでは公開Inklingで、CPUのみ、RTX 5090単独、RTX 5090＋RTX 3060の3構成で短い応答を確認。2枚構成では両方にモデルが配置された。長文・速度・Windowsでの複数GPUは未検証。
  - The public Inkling model produced a short response on Linux with CPU only, an RTX 5090, and an RTX 5090 plus RTX 3060. Both GPUs held model weights in the dual-GPU test. Long-context behavior, speed, and Windows multi-GPU remain unverified.
  - 在 Linux 上使用公开的 Inkling 模型，在纯 CPU、单 RTX 5090 和 RTX 5090＋RTX 3060 三种配置中验证了简短回复。双卡测试中两张显卡均加载了模型权重。尚未验证长上下文、速度或 Windows 多 GPU。

## α1.1.1 — 2026-12-07

[貢献者一覧 / Credits / 致谢](CREDITS.md)

- [PR #1](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/1) 一時ディレクトリがシンボリックリンクの場合のスモークテストを修正。 / Fixed smoke tests for symlinked temporary directories. / 修复临时目录为符号链接时的冒烟测试。
- [PR #2](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/2) Apple SiliconでCPUビルドに対応。 / Added CPU builds on Apple Silicon. / 支持 Apple Silicon CPU 构建。
- [PR #3](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/3) 短いコンテキストで自動校正できるよう修正。 / Fixed automatic calibration for short contexts. / 修复短上下文的自动校准。
- [PR #4](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/4) 読解差を再現する診断を追加（精度修正ではありません）。 / Added a reading diagnostic, not an accuracy fix. / 新增阅读诊断，不涉及精度修复。
- [PR #5](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/5) Windows ARM64とVulkanでの推論に対応。 / Added Windows ARM64 and Vulkan inference support. / 支持 Windows ARM64 和 Vulkan 推理。
- [PR #6](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/6) 64トークン境界での早期終了を再現する診断を追加。 / Added a diagnostic for early termination at the 64-token boundary. / 新增 64 token 边界提前结束的诊断。
- [PR #8](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/8) GGUFのネイティブ互換性を事前確認する手順を追加。 / Documented the native GGUF compatibility preflight. / 补充原生 GGUF 兼容性预检查说明。
- [PR #9](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/9) Apple Siliconで任意のMetalビルドに対応。 / Added opt-in Metal builds for Apple Silicon. / 为 Apple Silicon 新增可选的 Metal 构建。
- [PR #12](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/12) HierGenの計算用出力バッファを削減。プロセス全体のピークメモリ削減を示すものではありません。 / Reduced HierGen compute output buffers; this does not establish a reduction in peak process memory. / 减少 HierGen 计算输出缓冲区，不代表进程峰值内存下降。
- [PR #13](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/13) 階層重みの校正を改善。実モデルの長文読解への効果は未検証。 / Improved hierarchy-sidecar calibration; long-context reading gains on real models have not been verified. / 改进层级权重校准，尚未验证实际模型的长文本阅读效果。

- [PR #14](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/14) 長文検索の末尾取りこぼしを修正し、複数のチャット形式に対応。実モデルの読解スコアは未確認。 / Fixed end-of-window retrieval and added multiple chat formats; real-model reading accuracy is unverified. / 修复检索窗口末尾的遗漏并支持多种聊天格式；尚未验证实际模型的阅读准确率。
- [PR #15](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/15) MTP投機デコードを任意で利用できるように変更。既定では無効。実モデルの速度は未検証。 / Added opt-in MTP speculative decoding, disabled by default; real-model speed is unverified. / 添加可选的 MTP 投机解码，默认关闭；尚未验证实际模型的速度。

## α1.1 — 2026-12-07 | Linux CUDA

- 公開ソースだけで Inkling サンプルを使う [Linux CUDA セットアップ](CUDA.md)を追加。RTX 5090で全49層をGPUに載せ、短い日本語応答を確認。WindowsのCUDA動作は未検証。
- Added a [public-source Linux CUDA build](CUDA.md) for the Inkling sample. Verified all 49 layers ran on an RTX 5090 and produced a short Japanese response. Windows CUDA has not been tested.
- 添加示例模型的 [Linux CUDA 源码安装说明](CUDA.md)，并在 RTX 5090 上验证全部 49 层加载到 GPU 并生成简短的日语回复。尚未验证 Windows CUDA。

## α1.0 — 2026-12-07

### 日本語

- PHOTON Rebuiltの試験版を公開。対応するGGUFから `.photon` への変換器と、HierGen推論用ランタイムのソースを収録。
- 日本語・英語・中国語の導入手順と、Hugging FaceのInklingサンプルモデルページを掲載。
- 富士通の公式実装ではないことと、モデル変換後の応答品質および長文読解に関する既知の制約を明記。

### English

- Published the experimental PHOTON Rebuilt source, including conversion from compatible GGUF models to `.photon` and a HierGen inference runtime.
- Added Japanese, English, and Simplified Chinese setup guides and a link to the Inkling sample model page on Hugging Face.
- Clarified that the implementation is unofficial and documented known limitations in conversion quality and long-context comprehension.

### 简体中文

- 发布 PHOTON Rebuilt 试验版源码，包括将兼容 GGUF 转换为 `.photon` 的转换器及 HierGen 推理运行时。
- 添加日语、英语和简体中文安装说明，以及 Hugging Face 上的 Inkling 示例模型页面链接。
- 明确本实现并非富士通官方项目，并说明模型转换后的回答质量和长文本理解方面的已知限制。
