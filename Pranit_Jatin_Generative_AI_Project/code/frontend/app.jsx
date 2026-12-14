import React, {useEffect, useRef, useState} from "react";
import {createRoot} from "react-dom/client";
import {AnimatePresence, MotionConfig, motion} from "framer-motion";
import {
  ArrowDownToLine, ArrowLeft, ArrowRight, ArrowUpRight, ChevronDown,
  FileText, Fingerprint, FlaskConical, ImageUp, LoaderCircle, MessageCircle, ScanLine, Search,
  ShieldCheck, Sparkles, X,
} from "lucide-react";

const navigation = [
  ["audit", "Claim audit", ScanLine], ["chat", "Evidence chat", MessageCircle],
];
const fade = {initial:{opacity:0,y:10}, animate:{opacity:1,y:0}, exit:{opacity:0,y:-6}, transition:{duration:.24}};
const samples = [
  {id:"sprint", name:"SPRINT", prompt:"Who was actually studied in SPRINT?", alt:"Illustrative SPRINT trial headline"},
  {id:"dapa-hf", name:"DAPA-HF", prompt:"Does the headline preserve the trial population?", alt:"Illustrative DAPA-HF trial headline"},
  {id:"tailorx", name:"TAILORx", prompt:"Which subgroups does this headline overlook?", alt:"Illustrative TAILORx trial headline"},
];
const flow = [
  [ScanLine,"Read the claim","Extract text from an article or screenshot."],
  [Search,"Find the source","Look up a study or an official drug label."],
  [MessageCircle,"Ask about evidence","Discuss the findings with cited follow-ups."],
];

async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Check the form and try again.");
  return body;
}

function App() {
  const [page,setPage] = useState("audit");
  const [audit,setAudit] = useState(null);
  const [claim,setClaim] = useState(0);
  const [messages,setMessages] = useState([]);
  const [sending,setSending] = useState(false);
  const [chatError,setChatError] = useState("");
  const title = navigation.find(item=>item[0]===page)[1];
  function navigate(next) {
    setPage(next);
    window.scrollTo({top:0,behavior:"instant"});
  }
  async function ask(question) {
    if (sending || !audit) return;
    setSending(true);
    setChatError("");
    const current = claim;
    setMessages(previous=>[...previous,{type:"question",text:question,claim:current}]);
    try {
      const reply = await request("/api/chat", {
        method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({audit_id:audit.audit_id,claim_index:current,question}),
      });
      setMessages(previous=>[...previous,{type:"answer",...reply,claim:current}]);
    } catch (error) {
      setChatError(error.message);
    } finally {
      setSending(false);
    }
  }
  function openChat(index) {
    setClaim(index);
    navigate("chat");
  }
  return <MotionConfig reducedMotion="user">
    <a className="skip" href="#main">Skip to content</a>
    <aside className="sidebar">
      <button className="brand" onClick={()=>navigate("audit")}>
        <span className="brand-mark"><ScanLine size={21}/></span>
        <span>Health Claim<span className="brand-last">Auditor</span></span>
      </button>
      <nav aria-label="Workspace">
        {navigation.map(([key,label,Icon])=><button key={key} aria-current={page===key?"page":undefined}
          className="nav-item" onClick={()=>navigate(key)}><Icon size={18}/><span>{label}</span></button>)}
      </nav>
      <div className="sidebar-foot"><ShieldCheck size={17}/><div><strong>Research workspace</strong><span>Local inference</span></div></div>
    </aside>
    <div className="work">
      <header className="topbar"><div><span>Workspace</span><span className="crumb">/</span><strong>{title}</strong></div>
      </header>
      <main id="main">
        <div hidden={page!=="audit"}>
          <AuditPage audit={audit} onAudit={value=>{setAudit(value);setClaim(0);setMessages([]);setChatError("");}} onChat={openChat}/>
        </div>
        <AnimatePresence mode="wait">
          {page==="chat"&&<motion.div key="chat" {...fade}><Chat audit={audit} claim={claim} setClaim={setClaim} messages={messages} sending={sending} error={chatError} ask={ask} goBack={()=>navigate("audit")}/></motion.div>}
        </AnimatePresence>
      </main>
    </div>
  </MotionConfig>;
}

function AuditPage({audit,onAudit,onChat}) {
  const [tab,setTab] = useState("text");
  const [text,setText] = useState("");
  const [medicine,setMedicine] = useState("");
  const [file,setFile] = useState(null);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState("");
  const [drag,setDrag] = useState(false);
  const [caseId,setCaseId] = useState(samples[0].id);
  const sample = samples.find(entry=>entry.id===caseId);
  const input = useRef(null);
  const article = useRef(null);
  const results = useRef(null);
  const running = useRef(false);
  function pick(next) {
    if (!next) return;
    if (next.size>8*1024*1024 || !["image/png","image/jpeg","image/webp"].includes(next.type)) {
      setError("Choose a PNG, JPG, or WebP image under 8 MB.");
      return;
    }
    setError("");
    setFile(next);
  }
  function loadLabelExample() {
    setTab("text");
    setText("What adverse reactions are listed in the atorvastatin label?");
    setMedicine("atorvastatin");
    setError("");
    requestAnimationFrame(()=>article.current?.focus());
  }
  async function run(example=null) {
    if (running.current) return;
    running.current = true;
    setBusy(true);
    setError("");
    const data = new FormData();
    if (example) data.set("case",example);
    else {
      if (tab==="text") data.set("text",text);
      if (tab==="image"&&file) data.set("image",file);
      if (medicine.trim()) data.set("medicine",medicine.trim());
    }
    try {
      onAudit(await request("/api/audit",{method:"POST",body:data}));
      requestAnimationFrame(()=>results.current?.scrollIntoView({block:"start",behavior:"smooth"}));
    } catch (issue) {
      setError(issue.message);
    } finally {
      running.current = false;
      setBusy(false);
    }
  }
  return <>
    <motion.section className="hero" {...fade}>
      <div className="hero-content">
        <h1>Check the claim.<br/><em>Follow the evidence.</em></h1>
        <p>Audit a health article or screenshot against clinical studies and official drug labels.</p>
      </div>
    </motion.section>
    <div className="compose-grid">
      <motion.section className="panel compose" {...fade} transition={{delay:.06,duration:.25}}>
        <div className="section-title"><span className="tile"><ScanLine size={19}/></span><div><h2>New claim audit</h2><p>Add the text or image you want to investigate.</p></div></div>
        <div className="tabs" role="group" aria-label="Input type">
          <button type="button" className={tab==="text"?"selected":""} aria-pressed={tab==="text"} onClick={()=>setTab("text")}><FileText size={16}/> Paste text</button>
          <button type="button" className={tab==="image"?"selected":""} aria-pressed={tab==="image"} onClick={()=>setTab("image")}><ImageUp size={16}/> Upload screenshot</button>
        </div>
        <form onSubmit={event=>{event.preventDefault();run();}}>
          {tab==="text" ?
            <div className="text-input"><label htmlFor="article">Article text or claim</label>
              <textarea id="article" ref={article} maxLength={12000} value={text} onChange={event=>setText(event.target.value)}
                placeholder="Paste a health claim, a headline, or an excerpt from an article…"/>
              <span>{text.length.toLocaleString()} / 12,000</span>
            </div>
            : <div className={`file-drop ${drag?"dragging":""}`} onDragOver={event=>{event.preventDefault();setDrag(true);}} onDragLeave={()=>setDrag(false)}
              onDrop={event=>{event.preventDefault();setDrag(false);pick(event.dataTransfer.files[0]);}}>
              <input ref={input} type="file" accept="image/png,image/jpeg,image/webp" hidden onChange={event=>pick(event.target.files[0])}/>
              {file ? <div className="file-name"><FileText size={20}/><strong>{file.name}</strong><button type="button" aria-label="Remove file" onClick={()=>{setFile(null);input.current.value="";}}><X size={17}/></button></div>
                : <button type="button" onClick={()=>input.current.click()}><ImageUp size={23}/><strong>Drop a screenshot or browse</strong><span>PNG, JPEG or WebP · up to 8 MB</span></button>}
            </div>}
          <details className="optional"><summary><ChevronDown size={15}/> Add a drug name for label lookup</summary>
            <label className="mt-2 block" htmlFor="medicine">Exact drug or product name</label>
            <input id="medicine" value={medicine} maxLength={60} onChange={event=>setMedicine(event.target.value)} placeholder="e.g. atorvastatin"/>
          </details>
          {error&&<p className="error" role="alert">{error}</p>}
          <div className="compose-footer">
            <p><ShieldCheck size={15}/> Images are processed locally.</p>
            <motion.button whileTap={{scale:.98}} type="submit" className="primary"
              disabled={busy||(tab==="text"?!text.trim():!file)}>{busy?<><LoaderCircle className="spin" size={17}/> Auditing</>:<>Run audit <ArrowRight size={17}/></>}</motion.button>
          </div>
        </form>
      </motion.section>
      <motion.aside className="panel example" {...fade} transition={{delay:.11,duration:.25}}>
        <div className="section-title"><span className="tile warm"><FlaskConical size={19}/></span><div><h2>Try an example</h2><p>Sample headlines based on real studies.</p></div></div>
        <label className="sr-only" htmlFor="sample-case">Sample screenshot</label>
        <select className="sample-select" id="sample-case" value={caseId} onChange={event=>setCaseId(event.target.value)}>
          {samples.map(item=><option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
        <div className="sample-image"><img src={`/assets/examples/${sample.id}.png`} alt={sample.alt}/></div>
        <p>{sample.prompt}</p>
        <button className="secondary" disabled={busy} onClick={()=>run(sample.id)}>Audit the {sample.name} example <ArrowUpRight size={17}/></button>
        <div className="sample-actions">
          <a className="sample-download" href={`/assets/examples/${sample.id}.png`} download><ArrowDownToLine size={14}/> Download screenshot</a>
          <button type="button" className="sample-download" disabled={busy} onClick={loadLabelExample}><FileText size={14}/> Try a drug label</button>
        </div>
      </motion.aside>
    </div>
    {audit ? <div ref={results} className="results-anchor"><Results audit={audit} onChat={onChat}/></div>
      : <section className="workflow" aria-label="How the audit works">{flow.map(([Icon,label,detail])=><div key={label}><Icon size={18}/><div><strong>{label}</strong><p>{detail}</p></div></div>)}</section>}
  </>;
}

function Sources({sources}) {
  return <div className="sources">{sources.map((source,i)=><details key={source.url+source.section}>
    <summary><span>{i+1}</span><div><strong>{source.title}</strong><small>{source.kind} · {source.section}</small></div><ChevronDown size={17}/></summary>
    <blockquote>{source.excerpt}</blockquote>
    <a href={source.url} target="_blank" rel="noreferrer">View original source <ArrowUpRight size={14}/></a>
  </details>)}</div>;
}

function Results({audit,onChat}) {
  return <motion.section className="results" {...fade} aria-labelledby="results-label">
    <div className="results-head"><div><h2 id="results-label">Audit findings</h2><p>{audit.claims.length} {audit.claims.length===1?"claim":"claims"} reviewed</p></div></div>
    <div className="trace"><Fingerprint size={17}/>{audit.tools.map(tool=><span key={tool}>{tool}</span>)}</div>
    {audit.claims.map((claim,i)=><article className="panel finding" key={claim.claim}>
      <div className="finding-top"><span className={`status ${claim.status==="Scope mismatch"?"amber":""}`}>{claim.status}</span>
        <button className="secondary" onClick={()=>onChat(i)}><MessageCircle size={15}/> Ask about this claim</button></div>
      <h3>{claim.claim}</h3>
      <p>{claim.note}</p>
      {claim.sources.length>0&&<Sources sources={claim.sources}/>}
    </article>)}
    {audit.screening&&<div className="model-note"><strong>Multimodal screen · {audit.screening.label}</strong><p>{audit.screening.detail}</p>{audit.screening.configuration&&<p>Screening configuration · {audit.screening.configuration}</p>}</div>}
  </motion.section>;
}

function LinkedAnswer({answer,sources}) {
  return answer.split(/(\[\d+\])/g).map((chunk,i)=>{
    const n = /^\[(\d+)\]$/.exec(chunk);
    const source = n && sources[Number(n[1])-1];
    return source ? <a key={i} href={source.url} target="_blank" rel="noreferrer" aria-label={source.title}>{chunk}</a> : <React.Fragment key={i}>{chunk}</React.Fragment>;
  });
}

function Chat({audit,claim,setClaim,messages,sending,error,ask,goBack}) {
  const [question,setQuestion] = useState("");
  const current = messages.filter(item=>item.claim===claim);
  const sources = audit?.claims[claim]?.sources ?? [];
  const prompts = sources.some(source=>source.kind==="DailyMed")
    ? ["What adverse reactions does the label list?", "Which part of the label contains this information?"]
    : ["Who was included in the study?", "What outcome did the study measure?", "Does the evidence support the full claim?"];
  const end = useRef(null);
  useEffect(()=>{if(current.length) end.current?.scrollIntoView({block:"nearest",behavior:"smooth"});},[current.length,sending]);
  return <>
    <div className="page-intro"><h1>Evidence chat</h1><p>Ask follow-up questions about the sources in your audit.</p></div>
    {!audit?<section className="panel blank"><MessageCircle size={26}/><h2>Start with a claim audit</h2><p>Try the SPRINT screenshot in Claim Audit, then ask who was included in the study.</p><button className="primary" onClick={goBack}><ArrowLeft size={16}/> Go to claim audit</button></section>
      : <section className="panel chat">
        <label htmlFor="chat-claim">Audited claim</label>
        <select id="chat-claim" value={claim} onChange={event=>setClaim(Number(event.target.value))}>
          {audit.claims.map(({claim:text},i)=><option key={text} value={i}>{text}</option>)}
        </select>
        <div className="conversation" role="log" aria-label="Evidence conversation">
          {!current.length&&<div className="prompts"><p>Explore the evidence behind this claim.</p>
            {prompts.map(text=><button className="secondary" onClick={()=>ask(text)} disabled={sending} key={text}>{text}</button>)}</div>}
          {current.map((item,i)=><motion.div key={i} {...fade} className={`message ${item.type}`}>
            {item.type==="question"?item.text:<><small><Sparkles size={14}/>{item.mode}</small><div><LinkedAnswer {...item}/></div>
              {item.sources.length>0&&<Sources sources={item.sources}/>}</>}</motion.div>)}
          {sending&&<div className="loading" role="status"><LoaderCircle className="spin" size={16}/> Reading the evidence…</div>}
          {error&&<p className="error" role="alert">{error}</p>}<div ref={end}/>
        </div>
        <form className="chat-composer" onSubmit={event=>{event.preventDefault();if(question.trim().length>=5){ask(question.trim());setQuestion("");}}}>
          <label className="sr-only" htmlFor="ask">Your question</label><input id="ask" placeholder="Ask about the evidence…" value={question} onChange={event=>setQuestion(event.target.value)} maxLength={550}/>
          <button className="primary" disabled={sending||question.trim().length<5}>Send <ArrowRight size={16}/></button>
        </form>
      </section>}
  </>;
}

createRoot(document.getElementById("root")).render(<App/>);
