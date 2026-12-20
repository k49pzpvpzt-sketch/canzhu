# 這三個技能的來源

來源：https://github.com/gamedev-skills/awesome-gamedev-agent-skills
版本：commit 4a1a306d4edd3b7668012d3f5a2849246ed5be10（2026-12-20 取得）
授權：Apache-2.0，原授權與 NOTICE 在同資料夾的 LICENSE-awesome-gamedev-agent-skills、NOTICE-awesome-gamedev-agent-skills。

只取這三個，檔案內容與原版逐字相同，沒有改動：
- game-feel：打擊、跳躍、拾取等動作的手感（震動、停頓、縮放）
- prototype-fast：快速做一次性原型，判斷一個玩法值不值得做
- web-game-playtest：用瀏覽器實際操作網頁遊戲並截圖檢查

2026-12-20 已逐行檢查：沒有 hooks、沒有連外網址呼叫、沒有上傳或讀取遊戲以外檔案的指示、沒有隱藏字元。
web-game-playtest/scripts/playtest.mjs 只開本機遊戲（localhost 或本機 HTML 檔），離線模式會擋網路，只把截圖和報告寫進新的資料夾；要跑它需要另外安裝 Playwright，這次沒有安裝。
