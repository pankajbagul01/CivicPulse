import { useEffect, useMemo, useState } from "react";
import {
  Activity, AlertCircle, ArrowDownRight, ArrowRight,
  BarChart3, BookOpen, BrainCircuit, CheckCircle2, ChevronDown,
  ClipboardList, Clock3, Database, Download, FileText, Gauge, Home, Info,
  Lightbulb, Menu, MessageSquareText, Search, ShieldCheck,
  Sparkles, Target, X, Zap
} from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Cell, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis
} from "recharts";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || (import.meta.env.DEV ? "http://localhost:8000/api" : "")).replace(/\/$/, "");

const NAV = [
  { id: "overview", label: "Overview", icon: Home },
  { id: "analyze", label: "Complaint analysis", icon: MessageSquareText },
  { id: "models", label: "Model intelligence", icon: BrainCircuit },
  { id: "confusion", label: "Confusion matrices", icon: BarChart3 },
  { id: "dataset", label: "Dataset insights", icon: Database },
  { id: "history", label: "Complaint history", icon: ClipboardList },
  { id: "methodology", label: "About & methodology", icon: BookOpen }
];

const CATEGORIES = ["Road", "Water", "Electricity", "Health", "Sanitation", "Other"];
const PRIORITIES = ["High", "Medium", "Low"];
const CATEGORY_INFO = {
  Road: "Potholes, damaged roads, broken pavements and road safety issues.",
  Water: "Water shortages, leaking pipelines and water quality concerns.",
  Electricity: "Power interruptions, damaged poles, streetlights and wiring issues.",
  Health: "Public health facilities, essential services and local health concerns.",
  Sanitation: "Garbage collection, waste disposal, drains and public cleanliness.",
  Other: "Civic complaints that do not fit the other available categories."
};
const SAMPLES = [
  "A large pothole near the school is causing traffic problems.",
  "There has been no water supply in our area for two days.",
  "The streetlight outside our building has not been working for a week.",
  "Garbage has been piling up near the residential building for several days.",
  "The public clinic has been without essential medicines since Monday."
];
const COLORS = ["#5476ef", "#20a67a", "#f0a44b", "#8b72dc", "#e27685", "#7a91a8"];

async function api(path, options = {}) {
  if (!API_BASE) {
    throw new Error("Backend URL is not configured. Set VITE_API_BASE_URL to your Render API URL ending in /api, then redeploy the frontend.");
  }
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options
  });
  if (!response.ok) {
    const body = await response.text();
    let message = body;
    try { message = JSON.parse(body).detail || body; } catch { /* Keep plain-text error responses readable. */ }
    throw new Error(message || `Request failed (${response.status})`);
  }
  return response.json();
}

function formatPercent(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return `${(Number(value) * (Number(value) <= 1 ? 100 : 1)).toFixed(1)}%`;
}
function prettyDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
}
function priorityClass(priority) {
  return priority === "High" ? "priority-high" : priority === "Medium" ? "priority-medium" : "priority-low";
}
function EmptyState({ icon: Icon = Info, title, children }) {
  return <div className="empty-state"><Icon size={25}/><strong>{title}</strong><span>{children}</span></div>;
}
function ErrorNote({ children }) {
  return <div className="error-note"><AlertCircle size={16}/><span>{children}</span></div>;
}
function MetricCard({ label, value, hint, icon: Icon, tone = "blue" }) {
  return (
    <div className="metric-card">
      <div className={`metric-icon ${tone}`}><Icon size={19}/></div>
      <div className="metric-copy">
        <span>{label}</span>
        <strong>{value ?? "—"}</strong>
        <small>{hint}</small>
      </div>
    </div>
  );
}
function SectionHeading({ eyebrow, title, description, action }) {
  return (
    <div className="section-heading">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>
      {action}
    </div>
  );
}
function Panel({ title, subtitle, action, children, className = "" }) {
  return (
    <section className={`panel ${className}`}>
      {(title || action) && <div className="panel-heading">
        <div>{title && <h3>{title}</h3>}{subtitle && <p>{subtitle}</p>}</div>
        {action}
      </div>}
      {children}
    </section>
  );
}

export default function App() {
  const [active, setActive] = useState("overview");
  const [mobileNav, setMobileNav] = useState(false);
  const [overview, setOverview] = useState(null);
  const [health, setHealth] = useState(null);
  const [performance, setPerformance] = useState(null);
  const [dataset, setDataset] = useState(null);
  const [confusion, setConfusion] = useState(null);
  const [history, setHistory] = useState([]);
  const [loadingDashboard, setLoadingDashboard] = useState(true);
  const [dashboardError, setDashboardError] = useState("");
  const [complaint, setComplaint] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState("");
  const [historySearch, setHistorySearch] = useState("");
  const [priorityFilter, setPriorityFilter] = useState("All");
  const [categoryFilter, setCategoryFilter] = useState("All");

  const refreshDashboard = async () => {
    setLoadingDashboard(true);
    setDashboardError("");
    const results = await Promise.allSettled([
      api("/analytics/overview"),
      api("/health"),
      api("/models/performance"),
      api("/models/confusion-matrix"),
      api("/dataset/summary"),
      api("/complaints?limit=1000")
    ]);
    if (results[0].status === "fulfilled") setOverview(results[0].value);
    if (results[1].status === "fulfilled") setHealth(results[1].value);
    if (results[2].status === "fulfilled") setPerformance(results[2].value);
    if (results[3].status === "fulfilled") setConfusion(results[3].value);
    if (results[4].status === "fulfilled") setDataset(results[4].value);
    if (results[5].status === "fulfilled") {
      const value = results[5].value;
      setHistory(Array.isArray(value) ? value : (value.items || value.complaints || []));
    }
    const failed = results.filter(r => r.status === "rejected");
    if (failed.length) {
      const reason = failed[0].reason;
      setDashboardError(reason instanceof Error
        ? `Some dashboard information could not be loaded. ${reason.message}`
        : "Some dashboard information could not be loaded. Check that the FastAPI backend is running and its endpoints are available.");
    }
    setLoadingDashboard(false);
  };

  useEffect(() => { refreshDashboard(); }, []);

  const submitPrediction = async (event) => {
    event.preventDefault();
    setPredictError("");
    setPrediction(null);
    if (complaint.trim().length < 8) {
      setPredictError("Please enter a complaint with a little more detail.");
      return;
    }
    setPredicting(true);
    try {
      const result = await api("/predict", {
        method: "POST",
        body: JSON.stringify({ complaint_text: complaint.trim() })
      });
      if (!result || !result.id || !result.category || !result.priority || !result.created_at) throw new Error("The server returned an incomplete prediction response.");
      setPrediction(result);
      refreshDashboard();
    } catch (error) {
      setPredictError(`Could not classify this complaint. ${error.message}`);
    } finally {
      setPredicting(false);
    }
  };

  const [historySort, setHistorySort] = useState("newest");
  const [selectedComplaint, setSelectedComplaint] = useState(null);
  const filteredHistory = useMemo(() => history.filter(item => {
    const text = `${item.complaint_text || item.text || ""} ${item.category || ""} ${item.priority || ""}`.toLowerCase();
    return text.includes(historySearch.toLowerCase())
      && (priorityFilter === "All" || item.priority === priorityFilter)
      && (categoryFilter === "All" || item.category === categoryFilter);
  }).sort((a,b) => historySort === "oldest" ? String(a.created_at).localeCompare(String(b.created_at)) : String(b.created_at).localeCompare(String(a.created_at))), [history, historySearch, priorityFilter, categoryFilter, historySort]);

  const pageTitle = NAV.find(item => item.id === active)?.label || "Overview";
  const go = (id) => { setActive(id); setMobileNav(false); };

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNav ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Activity size={22}/></div>
          <div><strong>CivicPulse</strong><span>CIVIC INTELLIGENCE</span></div>
          <button className="mobile-close" onClick={() => setMobileNav(false)} aria-label="Close menu"><X/></button>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <nav>
          {NAV.map(item => {
            const Icon = item.icon;
            return <button key={item.id} className={`nav-link ${active === item.id ? "active" : ""}`} onClick={() => go(item.id)}>
              <Icon size={18}/><span>{item.label}</span>{active === item.id && <span className="nav-active-dot"/>}
            </button>;
          })}
        </nav>
        <div className="sidebar-bottom">
          <div className="sidebar-project">
            <div className="sidebar-project-icon"><ShieldCheck size={17}/></div>
            <div><strong>Academic ML project</strong><span>TF-IDF + Linear SVM</span></div>
          </div>
          <div className="sidebar-foot">CivicPulse · Project demo</div>
        </div>
      </aside>

      {mobileNav && <button className="mobile-scrim" onClick={() => setMobileNav(false)} aria-label="Close navigation"/>}

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="mobile-menu" onClick={() => setMobileNav(true)} aria-label="Open menu"><Menu/></button>
            <div><span className="breadcrumb">CivicPulse <span>/</span></span><strong>{pageTitle}</strong></div>
          </div>
          <div className="topbar-right">
            <span className={`system-status ${health?.ready ? "connected" : "disconnected"}`}><i/> {health?.ready ? "API READY" : "API UNAVAILABLE"}</span>
            <button className="icon-button" title="Refresh dashboard" aria-label="Refresh dashboard" onClick={refreshDashboard}><Activity size={17}/></button>
            <div className="avatar" title="CivicPulse project">CP</div>
          </div>
        </header>

        <div className="page-content">
          {dashboardError && <ErrorNote>{dashboardError}</ErrorNote>}
          {active === "overview" && <OverviewPage overview={overview} performance={performance} dataset={dataset} history={history} health={health} loading={loadingDashboard} go={go}/>}
          {active === "analyze" && <AnalyzePage complaint={complaint} setComplaint={setComplaint} prediction={prediction} predicting={predicting} error={predictError} submit={submitPrediction}/>}
          {active === "models" && <ModelsPage performance={performance} loading={loadingDashboard}/>}
          {active === "confusion" && <ConfusionPage confusion={confusion} loading={loadingDashboard}/>}
          {active === "dataset" && <DatasetPage dataset={dataset} loading={loadingDashboard}/>}
          {active === "history" && <HistoryPage rows={filteredHistory} search={historySearch} setSearch={setHistorySearch} priority={priorityFilter} setPriority={setPriorityFilter} category={categoryFilter} setCategory={setCategoryFilter} sort={historySort} setSort={setHistorySort} selected={selectedComplaint} setSelected={setSelectedComplaint} loading={loadingDashboard}/>}
          {active === "methodology" && <MethodologyPage/>}
          <footer className="page-footer">
            <span>© CivicPulse · Academic machine learning project</span>
            <span>Predictions are decision-support outputs, not official civic determinations.</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

function OverviewPage({ overview, performance, dataset, history, health, loading, go }) {
  const categoryRows = dataset?.category_distribution || [];
  const priorityRows = dataset?.priority_distribution || [];
  const recent = history.slice(0, 5);
  const catAcc = performance?.category?.accuracy;
  const priAcc = performance?.priority?.accuracy;
  return <>
    <div className="hero-banner">
      <div className="hero-copy">
        <div className="hero-kicker"><Sparkles size={14}/> CIVIC COMPLAINT INTELLIGENCE</div>
        <h1>Understand complaints.<br/><em>Prioritize action.</em></h1>
        <p>CivicPulse uses traditional machine learning to classify civic complaints and estimate their priority, helping make incoming issues easier to understand and organize.</p>
        <button className="primary-button" onClick={() => go("analyze")}>Analyze a complaint <ArrowRight size={17}/></button>
      </div>
      <div className="hero-graphic">
        <div className="orbit orbit-one"/><div className="orbit orbit-two"/>
        <div className="hero-core"><Activity size={39}/></div>
        <div className="float-card float-top"><span className="float-dot green"/> Example category <b>Road</b></div>
        <div className="float-card float-bottom"><span className="float-dot amber"/> Example priority <b>Medium</b></div>
      </div>
      <div className="hero-grid"/>
    </div>

    <SectionHeading eyebrow="PROJECT SNAPSHOT" title="Your civic intelligence overview" description="Live information from the project API. Metrics appear when the backend is connected."/>
    <div className="metric-grid">
      <MetricCard label="App predictions" value={loading ? "…" : (overview?.total_complaints ?? "—")} hint="Saved application analyses" icon={ClipboardList} tone="blue"/>
      <MetricCard label="Dataset records" value={loading ? "…" : (dataset?.total_records ?? "—")} hint="Synthetic labeled dataset rows" icon={Database} tone="purple"/>
      <MetricCard label="Supported categories" value={dataset?.category_count ?? "—"} hint="Labels in dataset summary" icon={Target} tone="green"/>
      <MetricCard label="Priority levels" value={dataset?.priority_count ?? "—"} hint="Labels in dataset summary" icon={Gauge} tone="amber"/>
      <MetricCard label="Category accuracy" value={formatPercent(catAcc)} hint="Held-out evaluation result" icon={Target} tone="green"/>
      <MetricCard label="Priority accuracy" value={formatPercent(priAcc)} hint="Held-out evaluation result" icon={Gauge} tone="amber"/>
    </div>

    <div className="content-grid two-col">
      <Panel title="Dataset category distribution" subtitle="Counts from labeled dataset rows, not user-submitted complaints">
        {categoryRows.length ? <div className="chart-wrap">
          <ResponsiveContainer width="100%" height={250}>
            <BarChart data={categoryRows} margin={{top: 8, right: 10, left: -18, bottom: 4}}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#edf0f5"/>
              <XAxis dataKey="category" tick={{fontSize: 11, fill: "#758197"}} axisLine={false} tickLine={false}/>
              <YAxis tick={{fontSize: 11, fill: "#758197"}} axisLine={false} tickLine={false}/>
              <Tooltip/>
              <Bar dataKey="count" radius={[6,6,0,0]}>{categoryRows.map((entry, index) => <Cell key={entry.category} fill={COLORS[index % COLORS.length]}/>)}</Bar>
            </BarChart>
          </ResponsiveContainer>
        </div> : <EmptyState icon={BarChart3} title="No category data yet">Connect the dataset summary API to display category distribution.</EmptyState>}
      </Panel>
      <Panel title="Dataset priority breakdown" subtitle="Counts from labeled dataset rows">
        {priorityRows.length ? <div className="pie-layout">
          <ResponsiveContainer width="58%" height={230}>
            <PieChart><Pie data={priorityRows} dataKey="count" nameKey="priority" innerRadius={58} outerRadius={88} paddingAngle={4}>
              {priorityRows.map((row, i) => <Cell key={row.priority} fill={["#e26b75","#e7a64b","#25a47a"][i % 3]}/>)}
            </Pie><Tooltip/></PieChart>
          </ResponsiveContainer>
          <div className="legend-list">{priorityRows.map((row, i) => <div key={row.priority}><i style={{background:["#e26b75","#e7a64b","#25a47a"][i % 3]}}/><span>{row.priority}</span><b>{row.count}</b></div>)}</div>
        </div> : <EmptyState icon={Gauge} title="No priority data yet">Priority analytics will appear after the API returns stored counts.</EmptyState>}
      </Panel>
    </div>

    <div className="info-banner"><Info size={18}/><p><strong>System health:</strong> {health?.ready ? "The API and both saved prediction models are ready." : "The API is unavailable or its prediction models are not ready."} Dataset rows are synthetic; application predictions are counted separately.</p></div>

    <Panel title="Recent complaints" subtitle="Latest records from the complaint history" action={<button className="text-button" onClick={() => go("history")}>View all <ArrowRight size={14}/></button>}>
      {recent.length ? <div className="table-scroll"><table><thead><tr><th>Complaint</th><th>Category</th><th>Priority</th><th>Date</th></tr></thead><tbody>
        {recent.map((row, i) => <tr key={row.id || row._id || i}><td className="complaint-cell">{row.complaint_text || row.text}</td><td>{row.category}</td><td><span className={`priority-pill ${priorityClass(row.priority)}`}>{row.priority}</span></td><td>{prettyDate(row.created_at || row.timestamp)}</td></tr>)}
      </tbody></table></div> : <EmptyState icon={ClipboardList} title="No complaint history available">Analyze a complaint and connect the history endpoint to populate this section.</EmptyState>}
    </Panel>
  </>;
}

function AnalyzePage({ complaint, setComplaint, prediction, predicting, error, submit }) {
  const [showSamples, setShowSamples] = useState(false);
  const features = prediction?.explanation?.top_features || prediction?.top_features || [];
  const outOfScope = prediction?.is_in_scope === false || prediction?.status === "out_of_scope";
  return <>
    <SectionHeading eyebrow="PREDICTION WORKSPACE" title="Complaint analysis" description="Enter an English civic complaint. CivicPulse runs the trained category and priority pipelines on the text."/>
    <div className="analysis-layout">
      <Panel title="Complaint input" subtitle="Describe the civic issue in clear, simple language" className="input-panel">
        <form onSubmit={submit}>
          <div className="field-label-row"><label htmlFor="complaint">Complaint description</label><span>{complaint.length}/3000 characters</span></div>
          <textarea id="complaint" value={complaint} maxLength={3000} required minLength={8} onChange={e => setComplaint(e.target.value)} placeholder="Example: There is a large pothole near the public school. It is difficult for vehicles and pedestrians to pass safely..." rows={8}/>
          <div className="sample-row">
            <button type="button" className="text-button" onClick={() => setShowSamples(v => !v)}><Lightbulb size={15}/> Try a sample <ChevronDown size={14}/></button>
            <button type="button" className="text-button muted" onClick={() => setComplaint("")}>Clear text</button>
          </div>
          {showSamples && <div className="sample-list">{SAMPLES.map((sample, i) => <button type="button" key={i} onClick={() => {setComplaint(sample);setShowSamples(false);}}>{sample}<ArrowDownRight size={14}/></button>)}</div>}
          {error && <ErrorNote>{error}</ErrorNote>}
          <button className="primary-button full-button" type="submit" disabled={predicting}>{predicting ? <><span className="spinner"/> Analyzing complaint…</> : <><Zap size={16}/> Classify complaint</>}</button>
        </form>
        <div className="privacy-note"><ShieldCheck size={15}/> The text is sent to your configured project backend for prediction.</div>
      </Panel>

      <div className="result-column">
        {!prediction && <div className="result-placeholder">
          <div className="placeholder-icon"><BrainCircuit size={30}/></div>
          <h3>Prediction results will appear here</h3>
          <p>Submit a complaint to see the predicted category, priority and explanation generated by the model.</p>
          <div className="mini-flow"><span>Complaint text</span><ArrowRight size={14}/><span>TF-IDF</span><ArrowRight size={14}/><span>Linear SVM</span></div>
        </div>}
        {prediction && <>
          <div className="result-header"><div><div className="eyebrow">MODEL OUTPUT</div><h3>{outOfScope ? "Needs further review" : "Classification complete"}</h3></div><span className="success-chip"><CheckCircle2 size={14}/> Response received</span></div>
          {outOfScope ? <div className="outscope-box"><AlertCircle/><div><strong>Complaint may be outside the supported scope</strong><p>{prediction.message || "The system could not confidently identify this as a supported civic complaint. Please review it before routing."}</p></div></div> : <>
            <div className="prediction-cards">
              <div className="prediction-card"><span>Predicted category</span><strong>{prediction.category || "—"}</strong><small>{CATEGORY_INFO[prediction.category] || "Category returned by the model."}</small></div>
              <div className={`prediction-card priority-result ${priorityClass(prediction.priority)}`}><span>Predicted priority</span><strong>{prediction.priority || "—"}</strong><small>Model-estimated priority based on the complaint text.</small></div>
            </div>
            <Panel title="Suggested department" subtitle="Rule-based routing suggestion">
              <div className="department-row"><div className="department-icon"><ShieldCheck/></div><div><strong>{prediction.department || prediction.suggested_department || "Not provided by API"}</strong><span>{prediction.suggested_action || "Review the complaint and assign it to the appropriate civic team."}</span></div></div>
            </Panel>
            <Panel title="Model explanation" subtitle="TF-IDF contributions for the predicted category; these are not probabilities">
              {features.length ? <div className="feature-list">{features.slice(0,8).map((feature, i) => <div className="feature-item" key={`${feature.feature || feature.term}-${i}`}><span>{feature.feature || feature.term}</span><div className="feature-track"><i style={{width:`${Math.min(100, Math.abs(Number(feature.contribution ?? feature.score ?? 0))*100)}%`}}/></div><b>{Number(feature.contribution ?? feature.score ?? 0).toFixed(3)}</b></div>)}</div> : <EmptyState icon={Lightbulb} title="No explanation returned">Connect the explanation service to show class-specific feature contributions. No confidence percentage is invented here.</EmptyState>}
            </Panel>
          </>}
          <Panel title="Submitted complaint" subtitle={`Analyzed ${prettyDate(prediction.created_at)}`}><p className="submitted-text">{prediction.complaint_text}</p></Panel>
          <div className="result-disclaimer"><Info size={14}/> This is an academic decision-support prediction. It is not an official emergency assessment or government service.</div>
        </>}
      </div>
    </div>
  </>;
}

function ModelsPage({ performance, loading }) {
  const algorithms = performance?.comparison || performance?.algorithms || [];
  const category = performance?.category || {};
  const priority = performance?.priority || {};
  return <>
    <SectionHeading eyebrow="MODEL EVALUATION" title="Model intelligence" description="Understand how text is transformed into features and how the selected classifier makes predictions."/>
    <div className="model-flow">
      <div><span className="flow-number">01</span><div className="flow-icon"><FileText/></div><strong>Complaint text</strong><small>Raw English input</small></div><ArrowRight className="flow-arrow"/>
      <div><span className="flow-number">02</span><div className="flow-icon"><Database/></div><strong>Preprocessing</strong><small>Lowercase · stop words</small></div><ArrowRight className="flow-arrow"/>
      <div><span className="flow-number">03</span><div className="flow-icon"><Activity/></div><strong>TF-IDF</strong><small>Unigrams + bigrams</small></div><ArrowRight className="flow-arrow"/>
      <div><span className="flow-number">04</span><div className="flow-icon"><BrainCircuit/></div><strong>Linear SVM</strong><small>Two prediction pipelines</small></div>
    </div>
    <div className="content-grid two-col">
      <Panel title="Category classification" subtitle="Evaluation metrics from the backend">
        <div className="metric-line"><span>Accuracy</span><strong>{formatPercent(category.accuracy)}</strong></div>
        <div className="metric-line"><span>Macro F1-score</span><strong>{formatPercent(category.macro_f1)}</strong></div>
      </Panel>
      <Panel title="Priority classification" subtitle="Evaluation metrics from the backend">
        <div className="metric-line"><span>Accuracy</span><strong>{formatPercent(priority.accuracy)}</strong></div>
        <div className="metric-line"><span>Macro F1-score</span><strong>{formatPercent(priority.macro_f1)}</strong></div>
      </Panel>
    </div>
    <Panel title="Algorithm comparison" subtitle="Values are loaded from the model-performance API; no sample scores are hardcoded.">
      {algorithms.length > 0 && <div className="chart-wrap comparison-chart"><ResponsiveContainer width="100%" height={250}><BarChart data={algorithms.map(row => ({...row, name: `${row.task} · ${row.algorithm}`}))} margin={{top:8,right:10,left:0,bottom:48}}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="name" interval={0} angle={-20} textAnchor="end" height={60} tick={{fontSize:10}}/><YAxis domain={[0,1]} tickFormatter={value=>`${Math.round(value*100)}%`}/><Tooltip formatter={formatPercent}/><Bar dataKey="accuracy" name="Accuracy" fill="#5476ef" radius={[4,4,0,0]}/><Bar dataKey="macro_f1" name="Macro F1" fill="#20a67a" radius={[4,4,0,0]}/></BarChart></ResponsiveContainer></div>}
      {algorithms.length ? <div className="table-scroll"><table><thead><tr><th>Task</th><th>Algorithm</th><th>Accuracy</th><th>Macro F1</th></tr></thead><tbody>{algorithms.map((row,i)=><tr key={i}><td>{row.task}</td><td><strong>{row.algorithm}</strong></td><td>{formatPercent(row.accuracy)}</td><td>{formatPercent(row.macro_f1)}</td></tr>)}</tbody></table></div> : <EmptyState icon={BarChart3} title={loading ? "Loading evaluation…" : "Comparison data unavailable"}>Return a comparison array from GET /api/models/performance to display Logistic Regression, Naive Bayes and SVM results.</EmptyState>}
    </Panel>
    <div className="info-banner"><Info size={18}/><p><strong>Why Linear SVM?</strong> It is effective for high-dimensional sparse text features such as TF-IDF. CivicPulse trains separate pipelines for complaint category and priority. LinearSVC decision scores are not calibrated probabilities, so the interface does not label them as confidence percentages.</p></div>
  </>;
}

function ConfusionPage({ confusion, loading }) {
  const renderMatrix = (data) => {
    if (!data?.labels?.length) return <EmptyState icon={BarChart3} title={loading ? "Loading matrix…" : "Confusion matrix unavailable"}>Matrices require the saved held-out prediction CSV.</EmptyState>;
    const maximum = Math.max(1, ...data.matrix.flat());
    return <>
      <p className="matrix-count">{data.sample_count} held-out examples · Rows: actual · Columns: predicted</p>
      <div className="table-scroll matrix-scroll"><table className="confusion-table"><thead><tr><th>Actual ↓ / Predicted →</th>{data.labels.map(label => <th key={label}>{label}</th>)}</tr></thead><tbody>
        {data.matrix.map((row, i) => <tr key={data.labels[i]}><th>{data.labels[i]}</th>{row.map((count, j) => <td key={j} style={{backgroundColor: `rgba(73, 105, 238, ${0.06 + 0.46 * count / maximum})`, color: count / maximum > .48 ? "white" : "#26344a"}}>{count}</td>)}</tr>)}
      </tbody></table></div>
    </>;
  };
  return <>
    <SectionHeading eyebrow="HELD-OUT EVALUATION" title="Confusion matrices" description="Counts calculated from saved predictions on the held-out evaluation examples, with a fixed label order."/>
    <div className="content-grid two-col">
      <Panel title="Category classification" subtitle="Actual and predicted category labels">{renderMatrix(confusion?.category)}</Panel>
      <Panel title="Priority classification" subtitle="Actual and predicted priority labels">{renderMatrix(confusion?.priority)}</Panel>
    </div>
    <div className="info-banner"><Info size={18}/><p>Each cell counts examples with the row’s actual label and the column’s predicted label. These are held-out results, not predictions made on the deployed training set.</p></div>
  </>;
}

function DatasetPage({ dataset, loading }) {
  const cats = dataset?.category_distribution || [];
  const pris = dataset?.priority_distribution || [];
  const categoryTotal = cats.reduce((total, item) => total + Number(item.count || 0), 0);
  const largestCategory = [...cats].sort((a,b) => b.count - a.count)[0];
  return <>
    <SectionHeading eyebrow="DATA EXPLORATION" title="Dataset insights" description="Explore the dataset used by CivicPulse. Counts and distributions are retrieved from the backend."/>
    <div className="metric-grid three">
      <MetricCard label="Total records" value={dataset?.total_records ?? (loading ? "…" : "—")} hint="After the configured cleaning pipeline" icon={Database}/>
      <MetricCard label="Categories" value={dataset?.category_count ?? (loading ? "…" : "—")} hint="Distinct labels in the dataset" icon={Target} tone="green"/>
      <MetricCard label="Priority labels" value={dataset?.priority_count ?? (loading ? "…" : "—")} hint="Distinct labels in the dataset" icon={Gauge} tone="amber"/>
    </div>
    <div className="content-grid two-col">
      <Panel title="Category distribution" subtitle="Number of complaints in each category">
        {cats.length ? <ResponsiveContainer width="100%" height={285}><BarChart data={cats} margin={{top:8,right:10,left:-18,bottom:5}}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="category" tick={{fontSize:11}}/><YAxis tick={{fontSize:11}}/><Tooltip/><Bar dataKey="count" radius={[6,6,0,0]}>{cats.map((r,i)=><Cell key={r.category} fill={COLORS[i%COLORS.length]}/>)}</Bar></BarChart></ResponsiveContainer> : <EmptyState icon={BarChart3} title="No dataset distribution">Connect GET /api/dataset/summary.</EmptyState>}
      </Panel>
      <Panel title="Priority distribution" subtitle="Number of complaints in each priority group">
        {pris.length ? <ResponsiveContainer width="100%" height={285}><BarChart data={pris} margin={{top:8,right:10,left:-18,bottom:5}}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="priority"/><YAxis tick={{fontSize:11}}/><Tooltip/><Bar dataKey="count" radius={[6,6,0,0]} fill="#5476ef"/></BarChart></ResponsiveContainer> : <EmptyState icon={Gauge} title="No priority distribution">Connect GET /api/dataset/summary.</EmptyState>}
      </Panel>
    </div>
    <Panel title="Dataset details" subtitle={dataset?.dataset_name || "Dataset summary unavailable"}>
      <div className="metric-line"><span>Dataset type</span><strong>{dataset?.dataset_type || "—"}</strong></div>
      {largestCategory && categoryTotal > 0 && <div className="metric-line"><span>Largest category share</span><strong>{largestCategory.category}: {((largestCategory.count / categoryTotal) * 100).toFixed(1)}%</strong></div>}
      <p className="submitted-text">Category and priority charts show label counts in the cleaned dataset. These records are synthetic examples, not citizen submissions.</p>
    </Panel>
    <div className="info-banner"><Info size={18}/><p><strong>Dataset limitation:</strong> the project dataset is synthetic English complaint text. Strong results on synthetic test data do not automatically demonstrate performance on real public complaints.</p></div>
  </>;
}

function HistoryPage({ rows, search, setSearch, priority, setPriority, category, setCategory, sort, setSort, selected, setSelected, loading }) {
  const query = new URLSearchParams();
  if (category !== "All") query.set("category", category);
  if (priority !== "All") query.set("priority", priority);
  if (search.trim()) query.set("q", search.trim());
  const suffix = query.size ? `?${query}` : "";
  return <>
    <SectionHeading eyebrow="RECORD MANAGEMENT" title="Complaint history" description="Search and filter complaint records saved by the backend after analysis."/>
    <Panel title="All analyzed complaints" subtitle={`${rows.length} matching records`} action={<a className="primary-button export-link" href={`${API_BASE}/complaints/export.csv${suffix}`}><Download size={15}/> Export CSV</a>}>
      <div className="filter-bar">
        <div className="search-box"><Search size={16}/><input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search complaint text…"/></div>
        <select value={category} onChange={e=>setCategory(e.target.value)}><option>All</option>{CATEGORIES.map(c=><option key={c}>{c}</option>)}</select>
        <select value={priority} onChange={e=>setPriority(e.target.value)}><option>All</option>{PRIORITIES.map(p=><option key={p}>{p}</option>)}</select>
        <select aria-label="Sort complaints" value={sort} onChange={e=>setSort(e.target.value)}><option value="newest">Newest first</option><option value="oldest">Oldest first</option></select>
      </div>
      {rows.length ? <div className="table-scroll"><table><thead><tr><th>Complaint ID</th><th>Complaint</th><th>Category</th><th>Priority</th><th>Department</th><th>Created</th></tr></thead><tbody>
        {rows.map((row,i)=><tr key={row.id||i} onClick={()=>setSelected(row)} onKeyDown={e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();setSelected(row);}}} tabIndex={0} aria-label={`Open complaint ${row.id}`} className="clickable-row"><td>{row.id}</td><td className="complaint-cell">{row.complaint_text||row.text}</td><td>{row.category}</td><td><span className={`priority-pill ${priorityClass(row.priority)}`}>{row.priority}</span></td><td>{row.department||"—"}</td><td>{prettyDate(row.created_at)}</td></tr>)}
      </tbody></table></div> : <EmptyState icon={loading ? Clock3 : ClipboardList} title={loading ? "Loading complaint history…" : "No matching complaints"}>Check the API connection or submit a complaint from the analysis page.</EmptyState>}
    </Panel>
    {selected && <div className="modal-scrim" onClick={()=>setSelected(null)}><section role="dialog" aria-modal="true" aria-labelledby="complaint-detail-title" className="detail-modal" onClick={e=>e.stopPropagation()}><button className="icon-button modal-close" aria-label="Close complaint details" onClick={()=>setSelected(null)}><X size={17}/></button><h3 id="complaint-detail-title">Complaint details</h3><div className="metric-line"><span>Complaint ID</span><strong>{selected.id}</strong></div><p className="submitted-text">{selected.complaint_text}</p><div className="metric-line"><span>Category</span><strong>{selected.category}</strong></div><div className="metric-line"><span>Priority</span><strong>{selected.priority}</strong></div><div className="metric-line"><span>Department</span><strong>{selected.department}</strong></div><div className="metric-line"><span>Created</span><strong>{prettyDate(selected.created_at)}</strong></div></section></div>}
  </>;
}

function MethodologyPage() {
  const steps = [
    ["Data collection", "An English civic complaint dataset is prepared with complaint text, category and priority labels."],
    ["Data cleaning", "The project validates required columns and labels, removes exact duplicate records and flags suspicious text for review."],
    ["Preprocessing", "Text is lowercased and represented with TF-IDF using English stop-word removal and unigram/bigram features."],
    ["Model training", "Separate Linear SVM pipelines are trained for category classification and priority prediction."],
    ["Evaluation", "Models are compared using accuracy, precision, recall, macro F1 and confusion matrices on held-out data."],
    ["Prediction", "A new complaint is passed through both saved pipelines to return category and priority predictions."]
  ];
  return <>
    <SectionHeading eyebrow="PROJECT DOCUMENTATION" title="About CivicPulse" description="An academic machine learning system for English civic complaint classification and priority prediction."/>
    <div className="about-hero">
      <div className="about-symbol"><Activity size={31}/></div>
      <div><div className="eyebrow">PROJECT ABSTRACT</div><h3>Making civic complaints easier to understand and organize.</h3><p>CivicPulse applies traditional machine learning to classify the subject of an English civic complaint and estimate its priority. The project uses TF-IDF text features and Linear Support Vector Machines, with separate models for category and priority prediction.</p></div>
    </div>
    <Panel title="Methodology" subtitle="End-to-end workflow followed in the project">
      <div className="timeline">{steps.map((step,i)=><div className="timeline-item" key={step[0]}><div className="timeline-marker">{String(i+1).padStart(2,"0")}</div><div><strong>{step[0]}</strong><p>{step[1]}</p></div></div>)}</div>
    </Panel>
    <div className="content-grid two-col">
      <Panel title="Technology stack"><div className="stack-tags">{["Python","Pandas","scikit-learn","TF-IDF","Linear SVM","Joblib","FastAPI","React","Vite","Recharts","CSV history"].map(t=><span key={t}>{t}</span>)}</div></Panel>
      <Panel title="Scope and limitations"><ul className="clean-list"><li>Supports six predefined civic complaint categories.</li><li>Predicts High, Medium or Low priority.</li><li>Uses English complaint text only.</li><li>Training data is synthetic and may not reflect real-world language diversity.</li><li>Department routing is a suggestion, not a live government integration.</li><li>Predictions should be reviewed by a human before real-world action.</li></ul></Panel>
    </div>
  </>;
}
