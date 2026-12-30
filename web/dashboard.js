// Live GPU and cost figures, the training queue and a local history of recent outcomes.
import { el, set, act, post, modal, when } from "/ui.js";

export function dashboard(node, d, refresh) {
  const card = d.gpu?.card;
  const {items,paused} = d.queue;
  const control = async patch => { await post("/api/runs/queue",patch); await refresh(); };
  const stat = (label,n,unit) => el("div",{},el("b",{},n == null ? "—" : n + unit), el("span",{},label));
  const outcomes = d.runs.filter(r=>["failed","done","stopped"].includes(r.status)).slice(0,12);
  const cost = (d.usage || []).reduce((sum,r)=>sum+r.cost,0);
  const queue = () => {
    const m = modal("Training queue");
    const update = async patch => { await control(patch); m.close(); };
    m.show(el("div",{class:"stack"},
      el("p",{}, "Pausing holds waiting jobs. Use Save and stop for a running job. The server must stay open. Rented machines still bill while waiting."),
      act(paused ? "Resume queue" : "Pause queue",()=>update({paused:!paused})),
      items.map(({id,title,scheduled},i)=>{
        const date = el("input",{type:"datetime-local","aria-label":"Earliest start for "+title});
        return el("section",{class:"panel flat stack"},el("b",{},(i+1)+". "+title),
          el("div",{class:"row"}, act("Move up",()=>update({id,direction:-1}),{disabled:i===0}),
            act("Move down",()=>update({id,direction:1}),{disabled:i===items.length-1})),
          scheduled ? el("p",{}, "Earliest start " + when(new Date(scheduled).toISOString())) : null,
          el("div",{class:"row"},date,act("Set start",()=>update({id,when:date.value ? new Date(date.value).toISOString() : ""})),
            act("Clear time",()=>update({id,when:""}))));
      })));
  };
  set(node,el("div",{class:"row between"},el("h3",{},card?.name || "GPU telemetry unavailable"),
    el("div",{class:"row"},act(`Queue · ${items.length}${paused ? " · paused" : ""}`,queue),
      act("Notifications",()=>modal("Recent outcomes").show(el("div",{class:"stack"},outcomes.length ? outcomes.map(r=>
        el("a",{href:"#/runs/"+r.id,onclick:e=>e.currentTarget.closest("dialog")?.close()}, r.status+" · "+r.title, r.error ? el("div",{class:"small"},r.error):null)) : "No finished jobs."))))),
    el("div",{class:"bignums"},card ? [stat("GPU",card.utilisation,"%"),stat("Temperature",card.temperature," °C"),
      stat("Power",card.watts," W"),stat("VRAM used / total",Math.round(card.usedMiB/102.4)/10+" / "+Math.round(card.totalMiB/102.4)/10," GiB")]:null,
      stat("Free on data drive",d.freeBytes == null ? null : (d.freeBytes / 2**30).toFixed(1)," GiB"),
      stat("Estimated active rentals","$"+cost.toFixed(2),"")),
    cost ? el("a",{class:"small",href:"#/rent"},"Based on local rental records. Check active machines and billing.") : null);
}
