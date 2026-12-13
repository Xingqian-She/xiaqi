// 所有实走盘面、执子方与动作坐标来自 C++ 复盘；这里只做画布方向和视角换算。
export const $ = id => document.getElementById(id);
export const side = {B: "黑", W: "白"};
export const winner = g => g.black_result === 0 ? "D" : g.black_result > 0 ? "B" : "W";
export const outcome = g => winner(g) === "D" ? "和棋" : side[winner(g)] + "胜";
export const stamp = value => new Date(value).toLocaleString("zh-CN", {hour12: false});
export function element(tag, text, cls = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  return node;
}
const number = v => v == null ? "—" : v.toFixed(4);
const estimate = v => v == null ? "" : `折算胜率 ${((1 + v) * 50).toFixed(1)}%`;
const sign = player => player === "B" ? 1 : -1;
const svg = "http://www.w3.org/2000/svg";

function shape(parent, tag, attrs, text = "") {
  const node = document.createElementNS(svg, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  node.textContent = text;
  parent.append(node);
  return node;
}

function boardFrame(board, columns) {
  const n = columns.length;
  board.innerHTML = `<defs>
    <linearGradient id="wood" x2=".8" y2="1">
      <stop stop-color="#f5d290"/><stop offset=".55" stop-color="#efc27b"/><stop offset="1" stop-color="#e6b36b"/>
    </linearGradient>
    <radialGradient id="B" cx=".31" cy=".23" r=".76">
      <stop stop-color="#565b5e"/><stop offset=".55" stop-color="#212423"/><stop offset="1" stop-color="#101211"/>
    </radialGradient>
    <radialGradient id="W" cx=".32" cy=".26" r=".79">
      <stop stop-color="#fff"/><stop offset=".65" stop-color="#faf9f4"/><stop offset="1" stop-color="#d4d3cb"/>
    </radialGradient></defs><rect width="500" height="500" fill="url(#wood)"/>`;
  for (let i = 0; i < 140; ++i) {
    const x = 3.7 * i + Math.sin(i * 87) * 4;
    shape(board,"path",{d:`M${x} 0q${6*Math.sin(i)} 150 0 250t-2 250`,stroke:"#885421",
                        "stroke-opacity":.036, fill:"none"});
  }
  const grid = shape(board, "g", {stroke:"#60401f", "stroke-width":1.25});
  const labels = shape(board,"g",{fill:"#684822","font-size":16,"text-anchor":"middle"});
  const dx = 400 / (n-1);
  for (let i = 0; i < n; ++i) {
    const pos = 50 + dx * i;
    shape(grid,"path",{d:`M50 ${pos}h400 M${pos} 50v400`});
    for (const edge of [16,484]) {
      shape(labels,"text",{x:pos,y:edge+5},columns[i]);
      shape(labels,"text",{x:edge,y:pos+5},String(n-i));
    }
  }
  for (const [x,y] of [[2,2],[2,6],[6,2],[6,6],[4,4]])
    shape(board,"circle",{cx:50+x*dx, cy:50+y*dx,r:4.2,fill:"#51381f"});
  return shape(board,"g",{});
}

let stones;

function drawBoard(game, step, before, action) {
  if (!stones) stones = boardFrame($("board"),game.columns);
  const n = game.board_size;
  const frame = Math.min(game.move_count, Math.max(0, step - Number(before)));
  const dx = 400 / (n-1);
  stones.replaceChildren();
  [...game.boards[frame]].forEach((color, i) => {
    const cx = 50 + (i%n)*dx, cy = 450 - Math.floor(i/n)*dx;
    if (color !== ".") {
      shape(stones,"circle",{cx:cx+1,cy:cy+2,r:23,fill:"#301900",opacity:.24});
      shape(stones,"circle",{cx,cy,r:23,fill:`url(#${color})`});
    }
    if (i === action?.id) {
      shape(stones,"circle",{cx,cy,r:before?17:8.5,stroke:before?"#963929":color==="B"?"#fff":"#a44832",
                            "stroke-width":3,fill:"none","stroke-dasharray":before?"5,4":"none"});
    }
  });
}

export function renderTurn(round, game, step, position, view) {
  const entry = game.turns[step-1];
  const action = entry?.action;
  const player = game.players[Math.max(step-1,0)];
  const before = position === "before";
  const resign = entry && !action;
  const title = !entry ? "初始空盘" : resign ? `${side[player]}方认输 · 未落子` :
      `第 ${step} 手 · ${side[player]} ${action.vertex} (${action.id})`;
  $("moveTitle").replaceChildren(element("i","",`stone ${player}`),title);
  drawBoard(game, step, before, action);
  $("step").max = game.turns.length;
  $("step").value = step;
  $("progress").textContent = resign ? "认输" : `${step} / ${game.move_count}`;
  $("first").disabled = $("prev").disabled = !step;
  $("last").disabled = $("next").disabled = step === game.turns.length;

  const perspective = view === "turn" ? player : view;
  const k = perspective === player ? 1 : -1;
  const root = entry?.root;
  const v = root && k * root.v, mean = root && k * root.mean;
  $("value").textContent = number(v);
  $("mean").textContent = number(mean);
  $("valuePct").textContent = estimate(v);
  $("meanPct").textContent = estimate(mean);
  $("perspective").textContent = entry ? `${side[perspective]}方视角 · 落子前搜索` : "请选择一手查看搜索";
  const mode = round.budget_mode === "mixed" ? (root?.count === round.slow_budget ? "慢搜" : "快搜") : "固定预算";
  $("budget").textContent = root ? `${mode} · ${root.count} 次` : "";
  const fields = [
    ["p", "—", number(action?.p)], ["p_model","—",number(action?.p_model)],
    ["p_logit","—",number(action?.p_logit)], ["p_noise","—",number(action?.p_noise)],
    ["v",number(v),action ? number(-k * action.v) : "—"],
    ["mean",number(mean),action ? number(k * action.mean) : "—"],
    ["综合效用",number(root && k * root.utility),action ? number(k * action.utility) : "—"],
    ["回传均值（目）",number(root && k * root.score_mean),action ? number(k * action.score_mean) : "—"],
    ["回传标准差（目）",number(root?.score_stdev),number(action?.score_stdev)],
    ["模型均值（目）",number(root && k * root.model_score_mean),"—"],
    ["模型标准差（目）",number(root?.model_score_stdev),"—"],
    ["动态中心（目）",number(root && k * root.score_center),"—"],
    ["count",root?.count ?? "—",action?.count ?? "—"]
  ];
  $("fields").replaceChildren(...fields.map(cells => {
    const row = element("tr","","mean" === cells[0] ? "focus" : "");
    row.append(...cells.map(value => element("td",value)));
    return row;
  }));
  $("raw").textContent = action ?
    `子节点原值 · ${player === "B" ? "白" : "黑"}方 ${number(action.v)} · ${action.terminal ? "棋规终局" : "模型预测"}` : "";
  $("time").textContent = entry ? stamp(entry.time_ms) + "." + String(entry.time_ms%1000).padStart(3,"0") : "—";
  $("model").textContent = `Step ${round.model_step} · ${(round.checkpoint ? "已存档" : "内存权重") + " · " + round.model_version.slice(0,8)}`;
  const reason = {resignation:"认输",two_passes:"双停",move_limit:"手数上限"}[game.end_reason];
  const margin = game.black_margin == null ? "" : ` ${Math.abs(game.black_margin)} 目`;
  $("result").textContent = `${outcome(game)}${margin} · ${reason}${game.exempt?" · 认输豁免":""}`;
}

export function renderPlot(round, game, step, jump) {
  const plot = $("plot");
  const width = Math.max(250, plot.clientWidth);
  const left = 36, span = width - left - 15;
  const n = game.turns.length;
  const x = i => left + i * span / Math.max(1,n-1);
  const y = v => 67 - v * 56;
  plot.setAttribute("viewBox",`0 0 ${width} 156`);
  plot.replaceChildren();
  const label = (x,y,text) => shape(plot,"text",{x,y,fill:"#657770","font-size":11,"text-anchor":"middle"},text);
  for (const value of [1,.5,0,-.5,-1]) {
    shape(plot,"path",{d:`M${left} ${y(value)}h${span}`,stroke:value?"#e6ebe7":"#c0d0c7"});
    label(14,y(value)+4,String(value));
  }
  const threshold = round.resignation?.threshold;
  if (threshold != null) {
    for (const v of [threshold,-threshold])
      shape(plot,"path",{d:`M${left} ${y(v)}h${span}`,stroke:"#bd685c","stroke-dasharray":"6,5"});
  }
  const gap = Math.max(1,Math.ceil(n/(span/65)));
  for (let i = 0; i < n; i+=gap) label(x(i),145,String(i+1));
  for (const [key,color] of [["v","#b57933"],["mean","#11775c"]]) {
    const points = game.turns.map((entry,i) => `${x(i)},${y(entry.root[key]*sign(game.players[i]))}`);
    shape(plot,"polyline",{points:points.join(" "),stroke:color,fill:"none","stroke-width":2,"stroke-linejoin":"round"});
    if (step || n === 1) {
      const [cx,cy] = points[Math.max(0,step-1)].split(",");
      shape(plot,"circle",{cx,cy,r:4,fill:color,stroke:"white","stroke-width":1.2});
    }
  }
  if (step) shape(plot,"path",{d:`M${x(step-1)} 5v125`,stroke:"#3d514b","stroke-dasharray":"3,3"});
  plot.onclick = event => jump(1+Math.round((event.clientX-plot.getBoundingClientRect().left-left)/span*(n-1)));
  $("hits").replaceChildren(`黑 / 白触发线 ±${Math.abs(threshold)} · 点击曲线跳转。`);
  if (!game.hits.length) $("hits").append("本盘未触发试算。");
  for (const hit of game.hits) {
    const button = element("button",`${hit.threshold} · ${side[hit.player]} 第 ${hit.turn} 手`);
    button.onclick = () => jump(hit.turn);
    $("hits").append(button);
    shape(plot,"circle",{cx:x(hit.turn-1),cy:y(sign(hit.player)*game.turns[hit.turn-1].root.mean),
                         r:5,fill:"none",stroke:"#ae4c42","stroke-width":2});
  }
}
