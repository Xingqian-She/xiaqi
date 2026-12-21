import { $, element, stamp } from "./render.js";

const triggered = row => row.wins+row.draws+row.losses;
const percent = (n,d) => d ? (100*n/d).toFixed(2)+"%" : "—";

function table(columns,rows) {
  const result = element("table","");
  const header = result.createTHead().insertRow();
  header.append(...columns.map(value => element("th",value)));
  const body = result.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    row.append(...values.map(value => element("td",value)));
  }
  return result;
}

export function renderStudy(history, group) {
  const select = $("studyRound");
  const list = history.filter(r => r.resignation);
  if (!list.length) {
    $("studyInfo").textContent = "暂无试算结果。首批采棋完成后这里将显示统计。";
    $("studyTable").replaceChildren();
    $("history").replaceChildren();
    return;
  }
  const round = list.find(r => r.round_id===select.value) ?? list[0];
  select.replaceChildren(...list.map(r =>
    new Option(`第 ${r.round} 批 · ${r.board_size} 路 · Step ${r.model_step} · ${stamp(r.time)}`,r.round_id)));
  select.value = round.round_id;
  const trial = round.resignation;
  const data = trial[group];
  $("studyInfo").textContent = `本批采集 ${round.collected} 盘，当前样本 ${data.games} 盘。实际认输${trial.enabled ? "已开启" : "已关闭"}。同一方连续 ${trial.turns} 个己方回合的根搜索均值严格低于阈值时触发。`;
  $("studyTable").replaceChildren(table(
    ["阈值","折算胜率（和棋半胜）","触发盘数","触发率","后胜","和棋","后负","触发后胜率","平均触发手","共节省手数"],
    data.rows.map(r => {
      const n = triggered(r);
      return [r.threshold.toFixed(2),percent(1+r.threshold,2),n,percent(n,data.games),r.wins,r.draws,r.losses,
              percent(r.wins,n),n ? (r.turn_sum/n).toFixed(1) : "—",r.saved_moves];
    })));
  const historyTable = table(["采棋时间","批次","棋盘","模型步","样本量",...data.rows.map(r=>`${r.threshold.toFixed(2)} · 后胜 / 触发`)],
    list.map(r=>[stamp(r.time),r.round,`${r.board_size} 路`,r.model_step,r.resignation[group].games,...data.rows.map(target=>{
      const row = r.resignation[group].rows.find(a=>a.threshold===target.threshold);
      return row && triggered(row) ? `${row.wins} / ${triggered(row)}` : "—";
    })]));
  historyTable.tBodies[0].rows[list.indexOf(round)].classList.add("active");
  $("history").replaceChildren(historyTable);
}
