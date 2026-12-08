# EB 二樓整層 3D Gaussian Splatting（光達里程計 + T265 輔助）

用一台移動機器人錄的 12 段 ROS2 bag（4 個區域 × 3 個相機高度），重建整層二樓的 3D Gaussian Splatting 地圖。
**光達－慣性里程計（FAST-LIO2, Livox Mid-360）為主要位姿來源，Intel RealSense T265 為輔助**，影像來自 ZED2 左眼，訓練使用 gsplat 的 MCMC。

![三個高度同一位置（由上到下 h3 / h2 / h1）](docs/images/hall_lidar_version.jpg)

> **側視補拍版（2026-12-08，分支 `e1205`，Release [v5.0-e1205](../../releases/tag/v5.0-e1205)）**：新三高度版的資料再加上 2026-12-05 補錄的 18 段（3 個高度 × 相機朝前／左／右 × 順逆時針），讓側牆有正面拍攝的影像。12-05 側視影像 PSNR 23.67 → **28.13**，跨天測試 23.15 → **23.80**，自由視角下有破洞的視角 18.8 % → **4.6 %**。詳見[側視補拍版](#側視補拍版2026-12-08)。

> **新三高度版（2026-11-25，分支 `new3h`，Release [v4.0-new3h](../../releases/tag/v4.0-new3h)）**：EB_1121 的 h3 加上 2026-11-23 重錄的 h2、h1，**三個高度全部用新錄影**一起訓練的整層模型，附 Isaac Sim 場景（.usdz）。新資料 held-out 三個高度都在 30.5–31 dB。詳見[新三高度版](#新三高度版2026-11-25)。

> **EB_1121 重錄版（2026-11-22，分支 `eb1121`，Release [v3.0-eb1121](../../releases/tag/v3.0-eb1121)）**：用 2026-11-21 重新錄的一段 bag（整層、只有 h3 高度、南北走廊雙向、光線較亮）**單獨**訓練的整層模型。詳見[EB_1121 重錄版](#eb_1121-重錄版2026-11-22)。

> **v2（2026-11-19）**：關鍵影格加密一倍、整層切成 8 個分區、每張影像的曝光補償、光達牆面約束、各分區色彩校正。
> 排除曝光差異後 PSNR 30.96 → **31.33**（兩版都沒訓練過的同一批影像：30.29 → **31.29**），細節保留率 38% → 49%。詳見[v2 改進](#v2-改進2026-11-19)。

## 下載影片與模型

影片與模型檔太大，放在 [Releases](../../releases)（最新為 **v5.0-e1205**：加上側視補拍的整層模型＋Isaac Sim 場景；v4.0-new3h：新三高度整層模型＋Isaac Sim 場景；v3.0-eb1121 為只用新 h3 的模型；**v2.1**：Isaac Sim 碰撞場景＋各高度單獨影片；v2.0 為 v2 模型本身；v1.0 為上一版）：

**v2.1**

| 檔案 | 內容 |
|---|---|
| `floor2_h1_front*.mp4`、`floor2_h2_front*.mp4`、`floor2_h3_front*.mp4` | 修正後路線（route v3）的各高度單獨影片；原速 0.6 m/s、`_x1.5`、`_x2` |
| `EB2F_v2.usdz.part1`、`.part2` | Isaac Sim 場景（v2 高斯＋碰撞），2.9 GB，因單檔 2 GB 上限切成兩段，下載後 `cat EB2F_v2.usdz.part1 EB2F_v2.usdz.part2 > EB2F_v2.usdz` |
| `collision_floor.ply`、`collision_obstacles.ply`、`collision.usdc` | 碰撞網格（地板／牆面家具天花板），單獨使用 |

**v2.0**

| 檔案 | 內容 |
|---|---|
| `floor2_3heights_front*.mp4` | 繞整層一圈，三個高度上下同步（上 h3、中 h2、下 h1）；原速 0.6 m/s、`_x1.5`、`_x2` |
| `floor2_h3_front*.mp4` | 同一路線，只有 h3 |
| `floor2_v2_compressed.ply` | v2 整層模型（1,227 萬個高斯），SuperSplat 壓縮 PLY，620 MB |
| `floor2_v2_west.ply`、`floor2_v2_east.ply` | v2 整層模型的標準 3DGS PLY，因 GitHub 單檔 2 GB 上限，以 x = 23.9 m 切成東西兩半 |

v2 影片的虛擬相機：水平視角 75°（ZED 原生約 101°，畫面邊緣都是被斜看的牆）、離牆至少 0.55 m、下傾 4°。

## 側視補拍版（2026-12-08）

資料：新三高度版的三段（EB_1121 h3、EB_1123 h2 / h1）＋ **2026-12-05 補錄的 18 段**：h1 / h2 / h3 三個高度 × 相機朝前／左／右 × 順時針／逆時針繞整層。只朝前錄的話，側牆最多只會被斜看約 40°，轉頭看牆時就是一片糊斑；這次讓每一面牆都有正面的影像。

![側視影像比較（每列：照片 / 新三高度版 / 側視補拍版，影像都沒參與訓練）](docs/images/e1205_side_vs_new3h.jpg)

**流程重點**
- `run_1205_prep.sh`：每段 FAST-LIO2 → `relocalise_bag.py` → 關鍵影格（0.12 m / 5°）。12-05 錄側視時轉的是**整個感測器頭（光達＋ZED 一起）**，重定位後的光達位姿已經含有 ±90° 的朝向，所以**不能**再加 `--cam_yaw_deg`（加了會轉兩次，側視相機朝向差 180°，COLMAP 幾乎三角化不出點）。`estimate_cam_yaw.py` 留作檢查用。
- `run_e1205.sh`：21 段一起做一次 COLMAP BA（`refine_colmap.py --mount_per_session`，每段錄影各估一組相機安裝修正，約 [2.0, 0, −0.45]°）。29,437 張影像、140 萬個點，重投影誤差 1.53 → **0.96 px**；相對光達位姿的修正量中位數 4.2 cm / 0.53°。
- 素牆的側視影像幾乎沒有特徵點（例如 x 9–44 的南側長牆在 h1 / h2 的高度），BA 不會動到它們，所以直接沿用安裝修正後的光達位姿（`SIDE_MIN_OBS=30 SIDE_LOWOBS=prior`）。保留的側視影像從 7.6k 增加到 11.8k / 12.1k。
- 每個分區最多 400 萬個高斯（新三高度版每區都頂到 300 萬），訓練步數依影像數調整（6–12 萬步）。
- **12-05 是早上 10:50–11:30 錄的**，陽光照進西側大廳和樓梯間（x 2.5–10、y −10..7.5），牆面被照成橘色、還有光斑（過曝超過 5 % 的 501 張全部在這一區）。混著用會讓 p1a 在跨天測試掉 1.4 dB，所以**這一區排除 12-05 的 3,792 張影像**（`results/e1205/exclude_sun_and_test.json`），大廳維持 11 月的燈光。

**評估**（排除曝光差異的 PSNR，dB；測試影像都沒參與訓練）

| 測試影像 | 新三高度版 | **側視補拍版** |
|---|---|---|
| **跨天**：v2 那天錄的 483 張（兩個模型都沒用到那天的資料） | 23.15 | **23.80** |
| 12-05 側視（held-out） | 23.67 | **28.13** |
| 12-05 前視（held-out） | 24.93 | **27.81** |
| 11-21 / 11-23（held-out） | 29.28 | 28.97 |
| EB_1121 固定測試集（149 張） | 31.28 | 30.33 |

- 最後兩列是新三高度版自己訓練那幾趟錄影裡每隔幾張抽出來的影像，光線、曝光和訓練影像完全一樣，對只用那幾趟的模型有利。加入另一天的資料後，這兩列略降是預期的；判斷多天模型要看跨天那一列。
- 各分區的跨天比較：`results/e1205/partition_crossday_vs_new3h.txt`（8 區都持平或較好，p1b +1.5 dB）；驗證集：`results/e1205/partition_val.txt`。整層 1,675 萬個高斯。

**牆面覆蓋**（`wall_reshoot_map.py`：0.2–1.8 m 高的走廊牆，3 m 內最接近正面的訓練視角）

| | < 30° | 30–45° | > 45° |
|---|---|---|---|
| 新三高度版 | 35.0 % | 54.2 % | 10.8 % |
| **側視補拍版** | **89.4 %** | 6.4 % | 4.2 % |

![牆面覆蓋（綠：有接近正面的視角；紅：只被斜著掃過）](docs/images/e1205_wall_coverage.jpg)

剩下的紅色區塊約 21 m，集中在西側大廳的角落與凹處，以及東端兩個角落。

**自由視角測試**（`freeview_test.py`：101 個位置 × 3 個高度 × 每 30° 一個方向，共 3,636 個沒有照片的視角）

| | 有破洞（> 1 % 像素看穿）的視角 | 平均破洞面積 |
|---|---|---|
| 新三高度版 | 18.8 % | 0.76 % |
| **側視補拍版** | **4.6 %** | **0.15 %** |

![自由視角最差的 12 個視角（左：側視補拍版，右：新三高度版）](docs/images/e1205_freeview_worst.jpg)

- 第 1–6 列：南側走廊轉向近處的牆，新三高度版是一片尖刺狀浮點，側視補拍版是乾淨的牆面。
- 第 7–9 列：西南角電梯的不鏽鋼門（反光表面，兩個模型都模糊）。
- 第 10–12 列：**仍有的瑕疵**。x −8、y 0（h1 朝北）與 x 12、y 1.3（h2 朝西北）的素牆前面有浮點斑塊；同位置的照片是乾淨的灰牆。
- 腳本裡的「清晰度」（梯度平均）不能當品質指標：浮點的尖刺會讓它變高，要看並排圖。

**Isaac Sim 場景**：碰撞網格用三段新三高度錄影＋12-05 六段前視的光達（`--drop_dynamic` 去掉推車人員的腿），障礙物 60 萬個三角形 → `EB2F_e1205.usdz`（3.96 GB）。無頭測試：從實拍相機位置渲染正常；球落地停在 z = 0.142；丟向西側走廊牆面（y ≈ −4.5）在 y ≈ −4.29 彈回（`results/e1205/isaac_physics_render_test.txt`）。

![Isaac Sim 渲染（側視補拍版 usdz）](docs/images/e1205_isaac_render.jpg)

![三個高度同一位置（由上到下 h3 / h2 / h1），側視補拍版](docs/images/e1205_3heights.jpg)

**v5.0-e1205 Release 檔案**
| 檔案 | 內容 |
|---|---|
| `EB2F_e1205.usdz.part0`、`.part1`、`.part2` | Isaac Sim 場景（高斯＋碰撞），3.96 GB，切成三段：`cat EB2F_e1205.usdz.part0 EB2F_e1205.usdz.part1 EB2F_e1205.usdz.part2 > EB2F_e1205.usdz`，再用 `SHA256SUMS.txt` 核對 |
| `floor2_e1205_3heights_front.mp4`、`_x1.5`、`_x2` | 三個高度上下並排（上 h3 / 中 h2 / 下 h1）繞整層 |
| `floor2_e1205_h3_front` / `_h2_front` / `_h1_front`（各含 `_x1.5`、`_x2`） | 各高度單獨影片 |
| `floor2_e1205_compressed.ply` | 整層全部 1,675 萬個高斯，SuperSplat 壓縮 PLY，0.76 GB |
| `floor2_e1205.ply` | 整層單一檔標準 3DGS PLY（SH 3 階，2.00 GB）：去掉最透明的 827 萬個高斯（不透明度 < 0.021），剩 847 萬個；跨天測試 PSNR 23.80 → 23.79、側視 held-out 28.42 → 28.39 |
| `SHA256SUMS.txt` | 各檔與合併後 usdz 的校驗碼 |

usdz 的開法和新三高度版一樣（`scripts/isaac_open_usdz.py`，不要用 File > Open）；顯示記憶體需求較大，建議 12 GB 以上。

**重現**
```bash
scripts/run_1205_prep.sh     # 18 bags: FAST-LIO2 -> relocalise_bag.py -> sessions_lio_dense (no --cam_yaw_deg)
scripts/run_e1205.sh         # 21 sessions -> joint COLMAP BA (--mount_per_session) -> 8 partitions -> merge -> eval -> videos
scripts/run_e1205_isaac.sh   # collision mesh (--drop_dynamic) -> usdz -> headless Isaac test
python scripts/freeview_test.py data/EB_e1205_floor results/EB_e1205_gs/freeview \
       --ckpt E5=results/EB_e1205_gs/ckpts/ckpt_merged.pt N3H=results/EB_new3h_gs/ckpts/ckpt_merged.pt
```

## 新三高度版（2026-11-25）

資料：`bags/EB_1121`（2026-11-21，h3，相機離地約 1.27 m）＋ `bags/EB_1123_h2`、`bags/EB_1123_h1`（2026-11-23，整層，相機 z 0.49 / 0.06 m）。三段都先用 FAST-LIO2 跑出軌跡，再重新定位到樓層座標（`relocalise_bag.py`），然後**三段一起做一次 COLMAP BA**（`refine_colmap.py`），靠跨高度的特徵匹配把三個高度綁在一起：保留 11,112 / 11,263 張，相對光達位姿的修正量中位數 5.1 cm / 0.57°。訓練設定與 v2 / EB_1121 相同（8 分區、曝光補償、光達牆面約束、色彩校正），整層 1,231 萬個高斯。

![三個高度同一位置（由上到下 h3 / h2 / h1），新三高度版](docs/images/new3h_3heights.jpg)

**評估**（排除曝光差異的 PSNR，dB；測試影像都沒參與訓練）

| 模型 | 新 h1 | 新 h2 | 新 h3 | 全部（393 張） |
|---|---|---|---|---|
| **新三高度版** | **30.56** | **30.96** | **31.03** | **30.86** |
| EB_1121（只有新 h3） | 21.47 | 22.60 | 28.32 | 23.93 |
| v2（舊 h1+h2+h3） | 23.10 | 23.37 | 22.94 | 23.16 |

- 在 EB_1121 的固定 h3 測試集（149 張）上：新三高度版 31.28，EB_1121 32.33。三個高度共用同一批高斯，h3 約少 1 dB。
- 跨天的數字（新模型測舊資料 23.15、舊模型測新資料 23.16）主要反映兩次錄影之間燈光、反光、物品擺放不同，不代表品質差距。
- 各分區驗證集：`results/new3h/partition_val.txt`；COLMAP：`results/new3h/colmap_refine_log.txt`。

**Isaac Sim 場景**：`make_collision_mesh.py --session EB_1121,EB_1123_h2,EB_1123_h1`（三段新錄影的光達，h1 的光達貼近地面，牆腳也有掃到）→ 地板 2 萬、障礙物 60 萬個三角形；`make_isaac_usdz.py`（float、SH 3 階、沿 x 切 4 個 prim）→ 2.91 GB。無頭測試（`isaac_test_usdz.py`）：從實拍相機位置渲染正常；球落地後靜止；以 4 m/s 丟向牆面會停在牆前，不會穿牆（`results/new3h/isaac_physics_render_test.txt`）。

![Isaac Sim 渲染（新三高度版 usdz）](docs/images/new3h_isaac_render.jpg)

**v4.0-new3h Release 檔案**
| 檔案 | 內容 |
|---|---|
| `EB2F_new3h.usdz.part0`、`.part1` | Isaac Sim 場景（高斯＋碰撞），2.91 GB，因 GitHub 單檔 2 GB 上限切成兩段：`cat EB2F_new3h.usdz.part0 EB2F_new3h.usdz.part1 > EB2F_new3h.usdz`，再用 `SHA256SUMS.txt` 核對 |
| `floor2_new3h_3heights_front.mp4`、`_x1.5`、`_x2` | 三個高度上下並排（上 h3 / 中 h2 / 下 h1）繞整層 |
| `floor2_new3h_h3_front` / `_h2_front` / `_h1_front`（各含 `_x1.5`、`_x2`） | 各高度單獨影片，路線沿各自高度實際錄過的相機軌跡 |
| `floor2_new3h_compressed.ply` | 整層全部 1,231 萬個高斯，SuperSplat 壓縮 PLY，0.62 GB |
| `floor2_new3h.ply` | 整層單一檔標準 3DGS PLY（SH 3 階，2.00 GB）：去掉最透明的 384 萬個高斯（不透明度 < 0.011），剩 847 萬個；held-out PSNR 30.86 → 30.84 |
| `SHA256SUMS.txt` | 各檔與合併後 usdz 的校驗碼 |

**開啟 usdz**：不要用 File > Open 直接開（只會看到格線，高斯不會畫出來）。用 `python scripts/isaac_open_usdz.py EB2F_new3h.usdz`，或在 Script Editor 建立 Z 朝上的新 stage，再把 usdz 用 reference 掛進來。需要 Isaac Sim 6.1，顯示記憶體約 9 GB。

**重現**
```bash
scripts/run_1123_prep.sh     # EB_1123_h1/h2: FAST-LIO2 -> relocalise_bag.py -> sessions_lio_dense
scripts/run_new3h.sh         # 3 sessions -> joint COLMAP BA -> 8 partitions -> merge -> eval -> videos
python scripts/make_collision_mesh.py results/EB_new3h_gs/ckpts/ckpt_merged.pt data/EB_new3h_floor \
       results/isaac_usd_new3h/collision.ply --part_map data/floor2_lio/part8_new3h.json \
       --session sessions_lio_dense/EB_1121,sessions_lio_dense/EB_1123_h2,sessions_lio_dense/EB_1123_h1
python scripts/make_isaac_usdz.py results/EB_new3h_gs/ckpts/ckpt_merged.pt results/isaac_usd_new3h/collision \
       results/isaac_usd_new3h/EB2F_new3h.usdz
```

## EB_1121 重錄版（2026-11-22）

![同一視角：照片 / EB_1121 新模型 / v2（數字為曝光公平 PSNR）](docs/images/eb1121_new_vs_v2.jpg)

**資料**：一段 932 秒的 bag（27,731 張 ZED 影像，感測器與外參和 v2 相同）。整層走兩圈，南北走廊**來回雙向**都有；相機高度只有一個（1.27 m，等同 h3）。影像平均亮度 110（舊 p2_h2 為 57），清晰度（Laplacian 變異數中位數）53（舊為 42）。

**位姿**（光達為主）
| 步驟 | 結果 |
|---|---|
| FAST-LIO2 | 330 m 繞一圈回到起點差 0.58 m，z 漂移 ±0.3 m |
| `relocalise_bag.py`：每 1 秒子圖對 v2 的 2F 光達地圖做 point-to-plane 對齊 | 中位殘差 2.8 cm，15 cm 內 inlier 0.97，0 次跟丟 → 直接在 v2 的樓層座標系 |
| 關鍵影格（0.05 m / 2.5°） | 4223 張 |
| `refine_colmap.py`：光達位姿先驗的 COLMAP BA | 重投影 0.78 px，相機安裝角修正 2.03°（v2 為 2.29°），位姿修正中位 5.2 cm / 0.57°，保留 4193 張 |

**訓練**：與 v2 相同的設定與 8 個分區（每張新影像歸到最近 v2 相機的分區），MCMC 每區上限 300 萬高斯，合併後 1,279 萬個高斯。各分區驗證 PSNR 31.0–33.3（v2 各分區 23.5–27.9，v2 混了 12 段曝光不同的錄影）。

**評估（曝光公平 PSNR）**
| 模型 | 測試影像 | PSNR | LPIPS |
|---|---|---|---|
| EB_1121 新模型 | 自己留出的 149 張 | **32.33** | 0.199 |
| v2 | 自己留出的 h3 影像 | 31.89 | 0.270（三高度合計） |
| v2 | EB_1121 的 149 張 | 23.33 | — |
| EB_1121 新模型 | v2 固定的 483 張：h3 / h1、h2 | 21.3–26.4 / 19–24 | — |

- 各自在自己的資料上 PSNR 差不多，但 LPIPS 與上方並排圖顯示新模型的牆面、海報、暗走廊（p2/p4）明顯清楚。
- 兩個模型都**無法重現另一天的畫面**（約 23 dB）：兩次錄影之間燈光／地板與玻璃反光、物品位置不同，加上視角沒被拍過；所以交叉數字不代表「v2 差 9 dB」。
- 只錄了 h3 高度，h1/h2 視角品質差（19–24 dB）；要三個高度都好需補錄。

![EB_1121 COLMAP 俯視圖（30.9 萬個 SfM 點，紅線為相機軌跡）](docs/images/eb1121_colmap_topview.jpg)

**v3.0-eb1121 Release 檔案**
| 檔案 | 內容 |
|---|---|
| `floor2_eb1121_h3_front.mp4`、`_x1.5`、`_x2` | 新模型 h3 高度繞整層（route v3） |
| `floor2_eb1121_compressed.ply` | 新模型整層全部 1,279 萬個高斯，SuperSplat 壓縮 PLY，0.67 GB |
| `floor2_eb1121.ply` | **整層單一檔**標準 3DGS PLY（SH 3 階，2.00 GB）：為符合 GitHub 單檔 2 GB 上限，去掉最透明的 431 萬個高斯（不透明度 < 0.018），剩 847 萬個；曝光公平 PSNR 32.33 → 32.29 |
| `EB_1121_colmap.zip` | 4223 張關鍵影格 + COLMAP BA 模型（`sparse/0`）+ 訓練用資料集（`sparse_gsplat/0`），樓層座標、公尺 |
| `eb1121_new_vs_v2.jpg` | 照片 / 新模型 / v2 並排 |

**重現**
```bash
fast_lio/run/run_fastlio.sh bags/EB_1121 lio/EB_1121.tum 2.0        # FAST-LIO2
python scripts/relocalise_bag.py bags/EB_1121 lio/EB_1121.tum lio/floor/EB_1121.tum
python scripts/bag_to_colmap.py bags/EB_1121 sessions_lio_dense/EB_1121 --prep_only \
       --odom_dir lio/floor --no_planar --kf_dist 0.05 --kf_deg 2.5
python scripts/build_session_dataset.py init sessions_lio_dense/EB_1121 data/EB_1121_init
scripts/run_1121.sh    # COLMAP BA → 資料集 → 8 分區訓練 → 合併 → 評估 → 影片
```
相關結果檔在 `results/eb1121/`。

## 成果

在 415 張**所有分區都沒拿去訓練**的影像上評估：

| 版本 | 位姿來源 | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| 舊版 | T265 為主 + 光達合併 + COLMAP BA | 28.64 | 0.928 | 0.288 |
| **目前版本** | **FAST-LIO2 為主，T265 輔助** | **30.51** | **0.938** | **0.266** |

各區、各高度 PSNR：28.5～32.6（`results/eval_lidar_primary.json`）。

| 光達為主時的整層格局（4 區剛性 ICP，無尺度校正） | T265 誤差分布（BA 修正量，紅 = T265 偏差大） |
|---|---|
| ![](docs/images/floor_layout_lidar.png) | ![](docs/images/t265_error_map.png) |

## Isaac Sim 場景與碰撞（v2.1）

把 v2 整層模型和碰撞網格打包成一個 `.usdz`，在 Isaac Sim 6.1 直接開啟，按 Play 就有重力與碰撞。

| 實拍（上）vs Isaac Sim 渲染（下），p1 大廳 | p4 北走廊（視角跨過分塊接縫） |
|---|---|
| ![](docs/images/isaac_vs_photo_p1hall.jpg) | ![](docs/images/isaac_vs_photo_p4.jpg) |

**場景結構**（Z 軸朝上，單位公尺；整個場景上移 0.19 m，地板約在 z = 0）
- `/World/EB2F/Gaussians/Part0..3`：`ParticleField3DGaussianSplat`（OpenUSD 26.03 schema），1,227 萬個高斯，SH 3 階，float。
- `/World/EB2F/Collision/Floor`、`Obstacles`：隱形網格，`PhysicsCollisionAPI`＋三角網格碰撞。
- `/World/PhysicsScene`：重力 −Z。

**碰撞怎麼做**（`scripts/make_collision_mesh.py`）

![碰撞俯視圖：顏色 = 地板高度，黑點 = 0–1.5 m 的障礙物](docs/images/isaac_collision_topdown.jpg)

- **地板**：前處理時光達地圖的地板已被挖掉，換成合成地板，所以地板高度改從高斯模型量測：取各區錄影路徑 1 m 內、不透明且平躺的高斯的中位數（p1 −0.204、p2 −0.183、p3 −0.191、p4 −0.182 m），交界處平滑過渡。可走範圍 = 離路徑 2 m 內、0.15–1.5 m 高度沒有光達點、且和路徑相連的格子（約 400 m²）。
- **牆、家具、天花板**：4 區光達點（剛性 place_T 轉到整層座標，去掉合成地板點）→ 5 cm 體素 → 去除孤立點 → 膨脹 1 格 → marching cubes → 簡化到 60 萬個三角形。

**實測**（`scripts/isaac_test_usdz.py`，結果見 `results/isaac/physics_render_test.txt`）：從實拍相機位置渲染和照片一致；球掉落後停在地板上（誤差 1 cm 內）；球以 4 m/s 丟向牆面會停下並反彈，不會穿牆。

**打包注意事項**（`scripts/make_isaac_usdz.py`）
- 不用 Isaac 內建的 `omni.kit.converter.gsplat`：它逐點用 Python 迴圈、寫成 ASCII `.usda`，1,200 萬個高斯不實際。這裡改用 numpy → `Vt` 陣列直接寫二進位 `.usdc`。
- **單一 prim 的 SH 陣列超過 2 GB 時，渲染結果全黑，而且沒有任何錯誤訊息**，所以沿 x 軸切成 4 個 prim，畫面上看不到接縫。
- 半精度屬性（`scalesh` 等）能讓檔案小一半，但畫面明顯變髒（和 float 版相比 PSNR 29 dB），所以使用 float。

**開啟**：`python scripts/isaac_open_usdz.py EB2F_v2.usdz`，視角會放在 p1 大廳 h2 高度；或在 Isaac Sim 選 File → Open。顯示記憶體約需 9 GB，載入約 3 分鐘。
想看碰撞網格：Viewport 眼睛圖示 → Show By Type → Physics → Colliders。

**限制**：碰撞只涵蓋錄影路徑附近，門後的房間沒有地板；南側走廊實際只有約 1.6 m 寬。

## v2 改進（2026-11-19）

| 項目 | 做法 | 效果 |
|---|---|---|
| 關鍵影格加密 | 每 5 cm 或 2.5° 一張（原本 12 cm／5°），共 11,187 張 | BA 重投影誤差 0.86 → 0.82 px |
| 8 個分區 | 每個區域沿走廊主軸從中位數切兩半（`scripts/make_part_map.py`） | 各分區在 300 萬高斯的上限內有更多容量 |
| 曝光補償 | 訓練時每張影像學一組 RGB 增益＋偏移，只作用於 loss（`--exposure-comp`） | 各錄影段、各高度的亮度一致，結構不再遷就曝光 |
| 光達牆面約束 | 光達平面 5 cm 體素（擴張 10 cm）內的高斯：中心拉回平面、最薄軸對齊法線、變薄（`--wall-normals`，`scripts/make_surface_normals.py`） | 牆面高斯離牆距離中位數 3.6 → 1.1 cm；只作用在光達平面附近，地板下的反光高斯不受影響 |
| 色彩校正 | 曝光補償使每個分區的整體色調可自由漂移；以 200 張實拍擬合每區增益／偏移並寫回 SH（`scripts/colour_calibrate.py`） | 分區之間色調一致、整體顏色回到實拍 |

**評估**（`scripts/eval_colourfit.py`，`results/v2_dense_8part/`）。因為 v2 刻意輸出統一曝光，直接算的 PSNR 會下降（例如 p3_h2 那段錄影本身拍得比較亮），所以另外計算「每張影像先擬合整體增益／偏移，再算 PSNR」的公平指標：

| | v1（4 分區） | v2（8 分區） |
|---|---|---|
| 排除曝光差異的 PSNR（各自的保留影像） | 30.96 | **31.33** |
| 同上，兩版都沒訓練過的同一批 45 張影像 | 30.29 | **31.29** |
| 直接 PSNR | 30.51 | 26.61 |
| LPIPS | 0.266 | 0.270 |
| 細節保留率（渲染／實拍的細尺度能量） | 38% | **49%** |

| v1（上）與 v2（下），影片路線上相同位置 |
|---|
| ![](docs/images/v1_vs_v2_a.jpg) |
| ![](docs/images/v1_vs_v2_b.jpg) |

![統一曝光：左實拍、右 v2 渲染](docs/images/v2_unified_exposure.jpg)

**模糊的來源**：實拍影像的清晰度和亮度高度相關（暗的 p2、p4 只有亮的 p1 的一半），和移動速度幾乎無關，代表主因是光線不足造成的增益雜訊與相機降噪，不是動態模糊。要再明顯提升，需要重新錄影：補光、固定曝光（≤ 8–10 ms）與白平衡，並在走廊左右各走一趟，讓側牆有正面視角。

### 為什麼改成光達為主
`results/lio_vs_t265.txt`：T265 在走廊裡的路徑長度比 FAST-LIO 多 7～20%，並有多次重定位跳躍（最大 3.1 m，正好在出現「兩台飲水機」鬼影的大廳）。
FAST-LIO 在繞回起點的錄影段閉合誤差只有 3～25 cm；COLMAP BA 對光達位姿的修正中位數 3～4 cm（T265 時是 7～22 cm）。

| T265 為主的版本（大廳模糊、鬼影） | 光達為主的版本 |
|---|---|
| ![](docs/images/hall_t265_versions.jpg) | ![](docs/images/hall_lidar_version.jpg) |

## 流程

```
ROS2 bag (/livox/lidar, /livox/imu, /t265/odom, /zed/.../image/compressed, /tf_static)
 │
 ├─ FAST-LIO2 (fast_lio/run/run_fastlio.sh)              每段錄影的光達-慣性里程計 (TUM)
 ├─ 調平：路徑擬合沿走廊坡度 + 各段光達地圖的天花板平面    results/lio_trajectories/*.tum
 ├─ scripts/bag_to_colmap.py --prep_only --odom_dir      關鍵影格、相機位姿、10 s 光達子地圖
 ├─ scripts/merge_heights.py --rigid_only --planar       同一區域三個高度合併（x, y, z, yaw）
 ├─ scripts/refine_colmap.py (pycolmap 4)                SIFT + 位姿引導配對 + 帶位置先驗的 BA（含 ZED 安裝角 2.3°）
 ├─ scripts/place_layout_lio.py                          4 個區域放進同一座標系（剛性 ICP）
 ├─ scripts/build_floor2.py --strict                     整層資料集，只留 BA 修正 < 0.3 m 且 < 3° 的影像
 ├─ scripts/subset_dataset.py (VIS_R=12)                 依可見度切分區（v1：4 區；v2：PART_MAP=part_map_8.json 切 8 區）
 ├─ scripts/make_depth_dataset.py                        光達深度監督（≥1 m），移除沒有影像看過的初始點
 ├─ scripts/run_lio_train.sh / run_liod_train.sh         gsplat MCMC：每區 300 萬高斯、6 萬步、depth loss（v2 加 --exposure-comp --wall-normals）
 ├─ scripts/colour_calibrate.py                          v2：各分區色彩校正（曝光補償的整體色調）
 ├─ scripts/merge_partitions.py                          分區合併（交界 1.5 m 淡入淡出）＋評估
 └─ scripts/render_floor_video.py / make_route.py        沿錄影路線的平滑影片（三高度同步）
```

### 依賴
- ROS2 Jazzy、[FAST-LIO (ROS2 branch)](https://github.com/hku-mars/FAST_LIO) + `patches/fast_lio_ros2_jazzy.patch`（C++17、移除未使用的 pcl_ros、補 tf2_ros）
- `fast_lio/livox_ros_driver2_msgs/`：只含 `CustomMsg`/`CustomPoint` 訊息定義的 `livox_ros_driver2` 套件（不需 Livox SDK）
- [gsplat](https://github.com/nerfstudio-project/gsplat)（`patches/gsplat_base_commit.txt`）+ `patches/gsplat_simple_trainer.patch`（`--max-scale`、`--surface-grid`、`--exposure-comp`、`--wall-normals`）
- conda 環境：`gs`（torch, gsplat, open3d, mcap）與 `colmap`（pycolmap 4.x）

### 重要的訓練設定與教訓
- MCMC：`--visible-adam`、`--opacity-reg 0.001 --scale-reg 0.001`（暗走廊用預設 0.01 會崩潰）、`--no-normalize-world-space` 時 `noise_lr = 5e4·1.21/scene_scale²`、`depth_lambda = 0.05/scene_scale`
- 單一模型裝不下整層（300 萬高斯不夠）→ 4 個分區分別訓練再合併
- 不要用：bilateral grid、上限 400 萬＋packed（崩潰）、硬性光達表面約束（地板反光需要地板下的高斯，會崩潰）、合併後再刪高斯（PSNR −2 dB）
- 地板比 base_link 低約 0.2 m（ZED 在 h1 時離地約 0.23 m）

### 已知限制
只有一台朝前的相機、走廊偏暗：貼近鏡頭的側牆、近處家具（如大廳長桌）會有拖影，光滑地板的反光從錄影沒走過的位置看會糊；從走廊外或上方俯瞰時看得到模型外圍的雜亂高斯（訓練只約束「從走廊內看」的畫面）。

## 檔案
- `scripts/`：全部流程（含已不使用的實驗腳本）
- `fast_lio/`：FAST-LIO 離線執行腳本、參數、訊息套件
- `patches/`：對 FAST-LIO 與 gsplat 的修改
- `results/`：評估、光達軌跡、對齊參數
- `docs/`：圖片與渲染對照（左：實拍，右：渲染）
