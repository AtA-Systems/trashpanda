import React, {useState} from 'react';
import Link from '@docusaurus/Link';
import useBaseUrl from '@docusaurus/useBaseUrl';
import Layout from '@theme/Layout';
import s from './index.module.css';

function Soup() {
  return (
    <a className={s.soup} href="https://www.mommybear.rocks/" aria-label="soup (visit Mommy Bear)">
      <span>soup</span>.
      <svg aria-hidden="true" viewBox="0 0 64 56" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round">
        <path className={s.steam} d="M15 22c6-6-6-8 0-15m11 14c6-6-6-8 0-17m11 18c6-6-6-8 0-15" />
        <path d="M39 29 58 5M46 29 62 12" />
        <path fill="#e9a938" d="M4 28h52Q52 50 30 50T4 28Z" />
        <path d="M20 53h20M8 36h44" />
      </svg>
    </a>
  );
}

function Choice({label, options, value, change}: {
  label: string;
  options: string[];
  value: string;
  change: (option: string) => void;
}) {
  return (
    <fieldset className={s.choice}>
      <legend>{label}</legend>
      {options.map(option => (
        <label key={option}>
          <input type="radio" name={label} checked={value === option} onChange={() => change(option)} />
          {option}
        </label>
      ))}
    </fieldset>
  );
}

function ModelBench() {
  const [language, setLanguage] = useState('Portuguese');
  const [task, setTask] = useState('Rust');
  return (
    <section className={s.station} aria-labelledby="model-title">
      <div>
        <p className={s.label}>01 / Thought experiment</p>
        <h2 id="model-title">What goes into your model?</h2>
        <p>Pick a language and a coding task. In this proposed design, you can swap either part without replacing the reasoning core.</p>
        <Choice label="I speak" options={['Portuguese', 'English']} value={language} change={setLanguage} />
        <Choice label="I work in" options={['Rust', 'Python']} value={task} change={setTask} />
      </div>
      <div className={s.bench}>
        <div className={s.parts} aria-hidden="true">
          <div key={language}>
            <svg viewBox="0 0 64 64"><path d="M7 12h50v33H33L19 56V45H7Z"/><path d="M18 24h28M18 33h16"/></svg>
            {language}<small>Interface</small>
          </div>
          <div>
            <svg viewBox="0 0 64 64"><path d="M14 14h36v36H14ZM24 24h16v16H24Z"/>{[21,32,43].map(n => <path key={n} d={`M${n} 6v8m0 36v8M6 ${n}h8m36 0h8`}/>)}</svg>
            Reasoning<small>Fixed core</small>
          </div>
          <div key={task}>
            <svg viewBox="0 0 64 64"><path d="M19 20 6 32l13 12m26-24 13 12-13 12M38 11 26 53"/></svg>
            {task}<small>Specialist</small>
          </div>
        </div>
        <p role="status">{language === 'Portuguese' ? '“Por que este teste falha?' : '“Why does this test fail?'}” <span aria-hidden="true">→</span> Same reasoning core, {task} specialist.</p>
        <p>Unlike ingredients in a soup, these parts have to communicate. Can the core keep the meaning when the language changes?</p>
      </div>
    </section>
  );
}

function RoadMap({shared}: {shared: boolean}) {
  const end = shared ? 78 : 180;
  return (
    <svg className={s.map} aria-hidden="true" viewBox="0 0 480 240" fill="none" strokeLinecap="round" strokeLinejoin="round">
      <rect width="480" height="240" fill="#f7edce" />
      <path fill="#dde2ad" d="M0 40Q90 110 160 40T350 20L480 0H0ZM0 190Q130 130 230 205T480 165V240H0Z" />
      <path stroke="#99ced4" strokeWidth="26" d="M315 -20Q250 50 302 130T266 260" />
      {[[72,52],[99,33],[134,190],[240,121],[340,62],[366,48],[347,206],[46,201]].map(([x,y]) => (
        <g key={x} transform={`translate(${x} ${y})`} stroke="#315547" strokeWidth="3">
          <path d="M0 0v9"/><path fill="#75a583" d="M0-25-11 1H11Z"/>
        </g>
      ))}
      {['M60 122C140 122 130 23 225 51S300 78 412 78', `M60 122C125 122 170 220 260 178S348 ${end} 412 ${end}`].map((d,i) => (
        <g key={d}>
          <path d={d} stroke="#fff9e7" strokeWidth="22" />
          <path d={d} stroke={i ? '#345c79' : '#b73d29'} strokeWidth="14" />
          {i === 1 && <path d={d} stroke="white" strokeWidth="2.5" strokeDasharray="7 9" />}
        </g>
      ))}
      <circle cx="60" cy="122" r="10" fill="white" stroke="#293630" strokeWidth="5" />
      <text x="60" y="154" textAnchor="middle" fill="#293630" fontWeight="bold">Start</text>
      {[78, ...(!shared ? [180] : [])].map((y,i) => (
        <g key={y} transform={`translate(412 ${y})`} stroke="#293630" strokeWidth="3">
          <path fill="#fff9e7" d="M-18 7v-26L0-35l18 16V7Z" />
          <path fill={i ? '#6995aa' : '#e99f38'} d="M-25-16 0-39l25 23h-8L0-29-17-16Z" />
          <path fill="#925134" d="M-5 7V-7H5V7Z" />
          <text y="30" stroke="none" fill="#293630" textAnchor="middle" fontWeight="bold">{i ? 'Mill' : 'Workshop'}</text>
        </g>
      ))}
    </svg>
  );
}

function RedRoad() {
  const [destinations, setDestinations] = useState('Same');
  const shared = destinations === 'Same';
  return (
    <section className={s.station} aria-labelledby="road-title">
      <div>
        <p className={s.label}>02 / The red-road experiment</p>
        <h2 id="road-title">“Take the red road.”</h2>
        <p>Rocky arrives at the workshop. Did he follow the instruction? Imagine you can see where he ended up, but not how he got there.</p>
        <Choice label="Road destinations" options={['Same', 'Different']} value={destinations} change={setDestinations} />
        <Link className={s.link} to="/docs/research/record/COG-EXP-012B">Read the 12B results <span aria-hidden="true">→</span></Link>
      </div>
      <div className={s.postcard}>
        <RoadMap shared={shared} />
        <p role="status">{shared ? <><strong>We can’t tell.</strong> Both the solid red road and the dashed blue road lead to the workshop. A correct answer can hide a wrong turn.</> : <><strong>Now we can tell.</strong> Only the solid red road leads to the workshop. The dashed blue road ends at the mill.</>}</p>
      </div>
    </section>
  );
}

export default function Home() {
  const workshop = useBaseUrl('/img/trashpanda/workshop.webp');
  return (
    <Layout title="Rocky’s Workshop" description="Explore Trashpanda’s research into modular language models for developers, from bilingual reading experiments to the Closet Computer Test.">
      <main className={s.page}>
        <header className={s.hero}>
          <div>
            <p className={s.label}>Rocky’s workshop</p>
            <h1>Your model doesn’t need to know how to make <Soup /></h1>
            <p className={s.aside}>Unless you’re building a cooking assistant.</p>
            <p>Imagine asking for help in Portuguese while you write Rust and Python. Could a modular model on a desktop in your closet help as well as a frontier model? That’s the question behind Trashpanda.</p>
            <div className={s.actions}>
              <Link className={s.primary} to="/docs/research/understand">Explore the science <span aria-hidden="true">→</span></Link>
              <Link className={s.link} to="/docs/start-here">Start contributing <span aria-hidden="true">→</span></Link>
            </div>
          </div>
          <div className={s.photo}>
            <img src={workshop} alt="Rocky, a raccoon researcher in round spectacles, at his workshop desk." />
          </div>
        </header>
        <ModelBench />
        <RedRoad />
        <section className={s.notes} aria-labelledby="notes-title">
          <p className={s.label}>From the notebook</p>
          <h2 id="notes-title">First, can it read in two languages?</h2>
          <p>Before we try the Closet Computer Test, we’re asking whether one core can answer from a passage in either language and spot when the answer is missing. Even a perfect score wouldn’t tell us whether it can debug your code.</p>
          <div className={s.actions}>
            <Link className={s.link} to="/docs/research/findings">What worked and what failed <span aria-hidden="true">→</span></Link>
            <Link className={s.link} to="/docs/research/journal">Read the research journal <span aria-hidden="true">→</span></Link>
            <a className={s.link} href="https://aboriginal-armadillo.com/field-notes/building-a-modular-model-in-the-open">Field notes on the red road <span aria-hidden="true">↗</span></a>
          </div>
        </section>
      </main>
    </Layout>
  );
}
