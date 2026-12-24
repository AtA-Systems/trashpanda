import React from 'react';
import Link from '@docusaurus/Link';
import useBaseUrl from '@docusaurus/useBaseUrl';
import Layout from '@theme/Layout';
import s from './index.module.css';

const researchPaths = [
  {
    number: '01',
    label: 'Progression',
    title: 'Roadmap',
    text: 'Trace the milestones from interface composition to core interchange.',
    to: '/docs/research/roadmap',
  },
  {
    number: '02',
    label: 'Record',
    title: 'Experiments',
    text: 'Browse experiment records, measurements, and the questions they test.',
    to: '/docs/research/experiments',
  },
  {
    number: '03',
    label: 'Boundaries',
    title: 'Limits & failures',
    text: 'Read the constraints, negative results, and alternatives that keep each claim in scope.',
    to: '/docs/research/findings',
  },
  {
    number: '04',
    label: 'Independent check',
    title: 'Verify',
    text: 'Reproduce stored checks and inspect what a fresh run can—and cannot—show.',
    to: '/docs/research/reproduce',
  },
  {
    number: '05',
    label: 'Open work',
    title: 'Contribute',
    text: 'Suggest a counterexample, design question, or careful review.',
    to: '/docs/research/contribute',
  },
];

function ArchitectureDiagram() {
  return (
    <div className={s.diagram} aria-hidden="true">
      <div className={`${s.module} ${s.interfaceModule}`}>
        <span className={s.moduleIndex}>A</span>
        <strong>Reader</strong>
        <small>encode input</small>
      </div>
      <span className={s.connector} />
      <div className={`${s.module} ${s.coreModule}`}>
        <span className={s.moduleIndex}>B</span>
        <strong>Core</strong>
        <small>swap operation</small>
      </div>
      <span className={s.connector} />
      <div className={`${s.module} ${s.writerModule}`}>
        <span className={s.moduleIndex}>C</span>
        <strong>Writer</strong>
        <small>decode output</small>
      </div>
    </div>
  );
}

export default function Home() {
  const hero = useBaseUrl('/img/trashpanda/workshop.webp');

  return (
    <Layout
      title="Research into performant modular architecture"
      description="Trashpanda studies whether parts of a model can be swapped without retraining the rest."
    >
      <main className={s.page}>
        <section className={s.hero} aria-labelledby="hero-title">
          <div className={s.heroCopy}>
            <p className={s.eyebrow}><span aria-hidden="true" />Trashpanda / research notebook</p>
            <h1 id="hero-title">Can we swap parts of a model without retraining the rest?</h1>
            <p className={s.lede}>
              We test whether independently trained components can work together as well as a single model, and what that costs in time, memory and compute.
            </p>
            <p className={s.scopeNote}>
              Preliminary records only; no reviewed or published findings yet.
            </p>
            <div className={s.actions}>
              <Link className={s.primary} to="/docs/research/roadmap">Follow the roadmap <span aria-hidden="true">→</span></Link>
              <Link className={s.secondary} to="/docs/start-here">Start here <span aria-hidden="true">→</span></Link>
            </div>
          </div>
          <figure className={s.heroArt}>
            <img src={hero} alt="Rocky, a raccoon researcher, working at a computer in a workshop." />
          </figure>
        </section>

        <section className={s.question} aria-labelledby="question-title">
          <div className={s.sectionIntro}>
            <p className={s.eyebrow}><span aria-hidden="true" />01 / The question</p>
            <h2 id="question-title">What can change while the task still works?</h2>
            <p>
              A reader / encoder turns input into a shared representation, an interchangeable core operates on it, and a writer / decoder turns the result into output. For a simple swap, replace the reader, keep the core and writer fixed, and test whether answers hold up at lower cost. <Link to="/docs/research/architecture">Read the architecture contract.</Link>
            </p>
          </div>
          <ArchitectureDiagram />
          <div className={s.principles}>
            <div>
              <span className={s.principleNumber}>01</span>
              <h3>Swap one part</h3>
              <p>Freeze the other modules and change one boundary at a time.</p>
            </div>
            <div>
              <span className={s.principleNumber}>02</span>
              <h3>Define performance</h3>
              <p>Measure task quality, latency, throughput, memory, training work, and total compute.</p>
            </div>
            <div>
              <span className={s.principleNumber}>03</span>
              <h3>Test the failures</h3>
              <p>Change facts and wording; count retained, broken, and repaired answers.</p>
            </div>
          </div>
        </section>

        <section className={s.paths} aria-labelledby="paths-title">
          <div className={s.sectionHeading}>
            <div>
              <p className={s.eyebrow}><span aria-hidden="true" />02 / Read the record</p>
              <h2 id="paths-title">Choose a research path.</h2>
            </div>
            <p>
              Try the <Link to="/docs/research/milestones/ms07">MS7 Wikipedia assistant</Link> with
              public <a href="https://huggingface.co/trashpanda-ata/ms7-wiki-core">models</a> and
              {' '}<a href="https://huggingface.co/datasets/trashpanda-ata/ms7-wiki-data">data</a> on Hugging Face.
              {' '}<Link to="/docs/research/reproduce#ms7-public-artifacts">Verify the downloads</Link>.
            </p>
          </div>
          <nav className={s.pathGrid} aria-label="Research paths">
            {researchPaths.map(path => (
              <Link className={s.pathCard} key={path.number} to={path.to}>
                <span className={s.pathMeta}><span>{path.number}</span>{path.label}</span>
                <h3>{path.title}<span aria-hidden="true">↗</span></h3>
                <p>{path.text}</p>
              </Link>
            ))}
          </nav>
        </section>

        <section className={s.recordNote} aria-labelledby="record-title">
          <div>
            <p className={s.eyebrow}><span aria-hidden="true" />03 / Open questions</p>
            <h2 id="record-title">A good swap leaves a clear question behind.</h2>
          </div>
          <div className={s.recordCopy}>
            <p>
              Read the experiment records and journal for protocols, limits, and unresolved alternatives. Then use the open questions and <Link to="/docs/literature">related literature</Link> to test the next design choice.
            </p>
            <Link className={s.secondary} to="/docs/research/record/Cognition-Questions">Open questions <span aria-hidden="true">→</span></Link>
          </div>
        </section>
      </main>
    </Layout>
  );
}
