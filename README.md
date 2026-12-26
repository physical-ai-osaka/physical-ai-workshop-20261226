# robosim（12/26 イベント用）

Claude Code に日本語で頼んで、ロボットアーム（reBot Arm B601）のプログラムを作り、手元のシミュレータで試すための環境。
シミュレータは自分の PC の中だけで動く。サーバーも GPU も要らない。
シミュレータで作ったプログラムを、当日は運営が同じ形のまま実機で動かす。実機は reBot Arm B601 が 2 台（arm1 は RS、arm2 は DM。腕の長さが少し違うが、命令は手先の位置で書くので同じプログラムが両方で動く）で、8 グループが 4 グループずつ使う。実機を動かす部分はこのリポジトリには入っていない。

状態: 2026-12-25、ブランチ main。Windows と Linux（Ubuntu 22.04）で check・画面・MCP サーバーまで、Mac（macOS 15、Apple M4）で setup・check・画面まで確かめた。
Mac の check では `ARB_clip_control unavailable ...`（深さの細かさが少し落ちる、という警告）が 1 行出るが、そのままで動く。
画面の URL は、8765 番がほかのアプリに使われていると 8766 番などに変わる。`robosim view` などが出す URL を開く。
Linux で GPU のドライバが入った PC は、MuJoCo の描画が固まることがある。そのときは `MUJOCO_GL=egl`（だめなら `MUJOCO_GL=osmesa`）を付けて動かす。

## 要るもの

- [git](https://git-scm.com/)（このリポジトリとアームのモデルを取ってくる）
- [uv](https://docs.astral.sh/uv/)（Python とパッケージをそろえる道具）。Python は uv が自動で入れる
- [Claude Code](https://claude.com/claude-code)（VS Code の拡張機能でも、ターミナルでもよい）と、そのログイン
- ブラウザ（シミュレータの画面を見る）

## 課題（collect_real）

実機の机と同じ場面: コーヒーロボットと同じ作業台（合板・アルミの枠）、机の真ん中の箱のまわりに置いたお菓子 18〜22 個（16 種類から。個数・種類・場所・向きは回ごとに変わる。同じお菓子が 2 個あることもある）
（カルパス・チョコボール・チロルチョコ・キットカット・ブラックサンダーなど。本番の机では、種類も数も毎回変わる）、ダイソーのミニコンテナ。
5分のあいだに、できるだけたくさん箱（半透明のミニコンテナ）へ入れる（種類はどれでもよい。点数は付けず、箱に入った数を数える）。

使えるのは基本の動き（手先を動かす、指を開く・閉じる・回す、はさめたか調べる）と、上のカメラの写真、手のカメラの写真。
お菓子の一覧は出てこない。どこに何があるかは、写真から自分たちで見つける。
つかむ・置く・近くで見直すの手順は、参加者が自分たちで組み立てる。くわしくは [CLAUDE.md](CLAUDE.md)。

早く終わったチームには、次の課題が 2 つある: お菓子を積んで塔を作る `tower` と、チョコとそれ以外を 2 つの箱に分ける `collect_sort`。

## 使い方（Claude Code から）

まず取ってくる: `git clone https://github.com/physical-ai-osaka/physical-ai-workshop-20261226.git` → `cd physical-ai-workshop-20261226`（GitHub のログインは要らない）

0. はじめての PC では `uv run robosim setup` を一度だけ実行する（アームのモデルを取ってくる。下の「アームのモデルについて」）。
   続けて、本番で使うアームを `uv run robosim arm arm1`（チーム1〜4）か `uv run robosim arm arm2`（チーム5〜8）で選ぶ。上のカメラの付き方と指の開ける幅（アーム1 約 77mm、アーム2 約 55mm）が本番のアームに合う
1. このフォルダを VS Code で開く
2. Claude Code を開く。「MCP サーバー robosim を使ってよいか」と聞かれたら許可する
3. 「collect_real の課題をやりたい」と頼む
4. Claude が教えてくれる URL（http://127.0.0.1:8765/ ）をブラウザで開くと、アームが動く様子と、上のカメラ・手のカメラの映像が見られる

## 使い方（コマンドから）

```
uv run robosim check                              この PC で動くかを確かめる（1分ほど）
uv run robosim tasks                              課題の一覧
uv run robosim run solutions/my_plan.py          プログラムを走らせて、ブラウザで様子を見る
uv run robosim eval solutions/my_plan.py         配置を変えて 5 回走らせ、箱に入った数を数える
uv run robosim view                               場面だけを見る
```

初回は、必要なパッケージを取ってくるので少し時間がかかる。

Windows で「アプリケーション制御ポリシーによってこのファイルがブロックされました（os error 4551）」と出るときは、Windows 11 のスマート アプリ コントロールが、
署名の無い `robosim.exe` を止めている。`robosim` の前に `python -m` を付けると、このファイルを使わずに動かせる。例: `uv run python -m robosim view --task collect_real`

## 中身

- `src/robosim/sim.py` … シミュレータ本体（MuJoCo）。逆運動学、時間の進め方、描画
- `src/robosim/api.py` … プログラムから使う関数（`robot`、`scene`）
- `src/robosim/event/` … 課題 collect_real（実機の机・カメラのずれ・見た目）と、参加者が使える命令（`basic.py`）
  - `workcell/` 作業台の形、`mesh/` お菓子の形（`tools/blender/make_real_sweets.py` で作った）、`assets/` 机の模様と包装の絵
- `src/robosim/tasks.py` … お菓子と箱の定義
- `src/robosim/perception.py`・`cameras.py` … 上のカメラ・手のカメラの絵と、そこから物を見つける処理
- `src/robosim/viewer.py` … ブラウザに画面を出す小さなサーバー（同じ PC からだけ見える）
- `src/robosim/mcp_server.py` … Claude Code 用の道具（MCP サーバー）
- `src/robosim/flow.py`・`trace.py` … プログラムから流れ図を作り、いま動いている所を追う
- `solutions/` … 自分のプログラムを置く場所
- `CLAUDE.md` … Claude Code に読ませる説明（命令の一覧、守ること）
- `イベント用チェック手順.md` … 別の PC で、このリポジトリが動くかを確かめる手順

## アームのモデルについて

アームのモデル（B601-RS の URDF とメッシュ、arm2 用の B601-DM の形）は、このリポジトリに入っていない。メーカーの公開リポジトリ
Seeed-Projects/reBotArmController_ROS2 にライセンスの記載が無いので、ここからは再配布しない。
使う人が、最初に一度だけ次のどちらかを実行して、手元に取り込む（git と uv が要る。1〜2分）。

```
uv run robosim setup
bash tools/fetch_arm_model.sh     # 中身は同じ
```

公開元の決まった版（`src/robosim/setup_model.py` の `COMMIT`）から `src/rebotarm_bringup/description`（RS と DM）だけを取ってきて、
描画を軽くするためにメッシュを合計 約 218 万面から約 34 万面に粗くし、`src/robosim/assets/rebot_b601_rs/` に置く。
このフォルダは `.gitignore` に入れてあり、コミットされない。
12/25 までに取り込んだ人は、`git pull` のあとにもう一度 `uv run robosim setup` を実行する（腕の形が崩れていたのを直し、arm2 を DM の形にした。数秒〜1分）。

## 実機に合わせてあるところ

- 関節の範囲・強さ・トルクの上限・重力補償、指の強さとパッドの形・摩擦（実機の B601-RS のコードと、その MuJoCo のツインの値）
- 当たり判定（アームは机・箱・物・作業台の柱とぶつかる）
- 速さ: 手先 0.12 m/s まで、持っているあいだは 0.06 m/s まで。1つの動きごとにかかる時間も実機に合わせてある
- 上のカメラ・手のカメラの位置と中身の値（実機の校正の値）、色の写り方（実機の写真に合わせた）
- 上のカメラで見つける精度（実物のカメラと同じくらい）

合わせていないところ: 実機にある腕のたわみ（遠くで 5〜13mm 手前に止まる）は入っていない。

## 分かっている制限

- プログラムがロボットを動かさないまま回り続けると、20 秒で止める（`time.sleep` のような、外の関数の中で止まっている場合は止められない）
- 同じ PC でシミュレータを2つ同時に動かすと、内蔵グラフィックスの取り合いで極端に遅くなる
