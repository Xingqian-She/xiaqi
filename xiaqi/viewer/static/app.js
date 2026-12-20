import { $, element, outcome, winner, stamp, renderTurn, renderPlot } from "./render.js";
import { renderStudy } from "./study.js";

let rounds = [], round, game, step = 0, position = "after", view = "turn";
let history = [], historySize = -1, group = "natural", study = false;
let requestVersion = 0;
const url = new URL(location.href);
const initial = url.searchParams;

function notice(text = "") {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}

async function get(path) {
  const result = await fetch(path, {cache:"no-store"});
  if (!result.ok) throw new Error(result.status === 404 ? "对局已过期，请选择其他批次。" : "读取失败。");
  return result.json();
}

function showPage() {
  $("play").hidden = study || !game;
  $("empty").hidden = study || !!game;
  $("trial").hidden = !study;
  $("playTab").classList.toggle("active",!study);
  $("trialTab").classList.toggle("active",study);
  if (study) renderStudy(history,group);
  else if (game) draw();
}

function draw() {
  renderTurn(round,game,step,position,view);
  renderPlot(round,game,step,jump);
}

function jump(to) {
  if (!game) return;
  step = Math.max(0,Math.min(game.turns.length,Math.trunc(to)));
  draw();
  const params = new URLSearchParams({round:round.round_id,game:game.game_id,step});
  window.history.replaceState(null,"","?"+params);
}

function gameList() {
  $("round").value = round.round_id;
  $("roundTime").textContent = stamp(round.time);
  $("amount").textContent = `抽取 ${round.games.length} / ${round.collected}`;
  $("games").replaceChildren(...round.games.map(g => {
    const button = element("button","",`game${game.game_id===g.game_id?" active":""}`);
    button.append(element("i","",`stone ${winner(g)}`),outcome(g),element("small",`#${g.game_id}`),
                  element("span","","grow"),element("small",`${g.move_count} 手`));
    button.onclick = () => loadGame(round,g.game_id);
    return button;
  }));
  $("latest").hidden = round.round_id === rounds[0]?.round_id;
}

async function loadGame(target,id = target.games[0].game_id, start = 1) {
  const version = ++requestVersion;
  try {
    const data = await get(`/api/rounds/${target.round_id}/games/${id}`);
    if (version !== requestVersion) return;
    round = target;
    game = data;
    gameList();
    notice();
    jump(start);
    showPage();
    return true;
  } catch (error) {
    if (version !== requestVersion) return;
    if (round) $("round").value = round.round_id;
    notice(error.message);
  }
}

async function refresh() {
  try {
    const data = await get("/api/rounds");
    $("experiment").textContent = data.experiment;
    $("connection").textContent = "已连接";
    $("connection").classList.remove("off");
    const changed = data.rounds[0]?.round_id !== rounds[0]?.round_id;
    rounds = data.rounds;
    const current = rounds.find(r => r.round_id === round?.round_id);
    if (changed || !current) {
      $("round").replaceChildren(...rounds.map((r,i) => {
        const duplicate = rounds.some(other => r !== other && r.round === other.round && r.model_step === other.model_step);
        const suffix = duplicate ? " · "+stamp(r.time).slice(-8) : i ? "" : " · 最新";
        const option = new Option(`第 ${r.round} 批 · ${r.board_size} 路 · Step ${r.model_step}${suffix}`,r.round_id);
        option.title = stamp(r.time);
        return option;
      }));
      if (current) {
        $("round").value = current.round_id;
        $("latest").hidden = current === rounds[0];
      } else if (rounds.length) {
        const target = game ? undefined : rounds.find(r => r.round_id === initial.get("round"));
        const selected = target?.games.find(g => g.game_id === Number(initial.get("game")));
        const old = !!game || initial.has("round");
        const opened = await loadGame(selected ? target : rounds[0],selected?.game_id,
                                     selected ? Number(initial.get("step")) || 0 : 1);
        if (opened && old && !selected) notice("原对局已过期，已打开最新批次。");
      } else {
        round = game = undefined;
        $("empty").textContent = "暂无可复盘对局。等待采棋完成并发布首批数据。";
        showPage();
      }
    }
    if (data.history_size !== historySize) {
      history = await get("/api/resignation");
      historySize = data.history_size;
      if (study) renderStudy(history,group);
    }
  } catch {
    $("connection").textContent = "重连中";
    $("connection").classList.add("off");
    if (!game) $("empty").textContent = "服务暂不可用，正在尝试重新连接。";
  } finally {
    setTimeout(refresh,5000);
  }
}

function switchButtons(id,onChange) {
  const buttons = $(id).querySelectorAll("button");
  for (const b of buttons) b.onclick = () => {
    for (const other of buttons) other.classList.toggle("active",other === b);
    onChange(b.dataset.id);
  };
}
switchButtons("position",id => { position=id; draw(); });
switchButtons("view",id => { view=id; draw(); });
switchButtons("group",id => { group=id; renderStudy(history,group); });
$("round").onchange = e => loadGame(rounds.find(r=>r.round_id===e.target.value));
$("latest").onclick = () => loadGame(rounds[0]);
$("playTab").onclick = () => { study=false; showPage(); };
$("trialTab").onclick = () => { study=true; showPage(); };
$("studyRound").onchange = () => renderStudy(history,group);
$("first").onclick = () => jump(0);
$("last").onclick = () => jump(game.turns.length);
$("prev").onclick = () => jump(step-1);
$("next").onclick = () => jump(step+1);
$("step").oninput = e => jump(Number(e.target.value));
document.addEventListener("keydown",event => {
  if (study || !game || event.target.matches("select,input") || event.altKey || event.ctrlKey) return;
  const keys = {ArrowLeft:step-1,ArrowRight:step+1,Home:0,End:game.turns.length};
  if (Object.hasOwn(keys,event.key)) {
    event.preventDefault();
    jump(keys[event.key]);
  }
});
window.addEventListener("resize",() => { if (game && !study) renderPlot(round,game,step,jump); });
refresh();
