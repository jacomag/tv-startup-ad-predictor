import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { FaCheckCircle, FaLock, FaLockOpen, FaTv } from 'react-icons/fa';
import schemaData from './tv_ad_schema.json';
import trainRowsRaw from './tv_ad_train.json';
import testRowsRaw from './tv_ad_test.json';
import './App.css';

interface TurnOnRecord {
  id: number;
  simulated: boolean;
  timeOfDayIndex: number;
  platformIndex: number;
  adPolicyIndex: number;
  countryIndex: number;
  channelIndex: number;
  adShown: number;
}

interface ParameterInfo {
  name: string;
  group: string;
  value: number;
  reference: string;
}

interface CalibrationBin {
  binLabel: string;
  count: number;
  meanPredicted: number;
  meanObserved: number;
  idealLine: number;
  gap: number;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function parseRows(raw: number[][]): TurnOnRecord[] {
  return raw.map((row) => ({
    id: row[0],
    simulated: true,
    timeOfDayIndex: row[1],
    platformIndex: row[2],
    adPolicyIndex: row[3],
    countryIndex: row[4],
    channelIndex: row[5],
    adShown: row[6],
  }));
}

function encodeFeatures(rec: {
  timeOfDayIndex: number;
  platformIndex: number;
  adPolicyIndex: number;
  countryIndex: number;
  channelIndex: number;
}): number[] {
  const x = new Array(17).fill(0);
  x[0] = 1; // Intercept parameter (baseline setup)
  if (rec.timeOfDayIndex > 0) x[rec.timeOfDayIndex] = 1; // indices 1..4
  if (rec.platformIndex > 0) x[4 + rec.platformIndex] = 1; // indices 5..7
  if (rec.adPolicyIndex > 0) x[7 + rec.adPolicyIndex] = 1; // indices 8..9
  if (rec.countryIndex > 0) x[9 + rec.countryIndex] = 1; // indices 10..12
  if (rec.channelIndex > 0) x[12 + rec.channelIndex] = 1; // indices 13..16
  return x;
}

function dotProduct(weights: number[], features: number[]): number {
  let sum = 0;
  for (let i = 0; i < weights.length; i += 1) {
    sum += weights[i] * features[i];
  }
  return sum;
}

function fitLogisticMLE(records: TurnOnRecord[]): number[] {
  const numFeatures = 17;
  const weights = new Array(numFeatures).fill(0);
  const X = records.map((r) => encodeFeatures(r));
  const y = records.map((r) => r.adShown);
  const n = records.length;

  // Gradient ascent on exact log-likelihood (MLE)
  const learningRate = 0.8;
  const iterations = 600;

  for (let iter = 0; iter < iterations; iter += 1) {
    const grad = new Array(numFeatures).fill(0);
    for (let i = 0; i < n; i += 1) {
      const p = sigmoid(dotProduct(weights, X[i]));
      const diff = y[i] - p;
      for (let j = 0; j < numFeatures; j += 1) {
        if (X[i][j] !== 0) {
          grad[j] += diff * X[i][j];
        }
      }
    }
    for (let j = 0; j < numFeatures; j += 1) {
      weights[j] += (learningRate / n) * grad[j];
    }
  }
  return weights;
}

function computeLog10Score(probs: number[], outcomes: number[]): number {
  let score = 0;
  const eps = 1e-12;
  for (let i = 0; i < probs.length; i += 1) {
    const p = Math.min(1 - eps, Math.max(eps, probs[i]));
    if (outcomes[i] === 1) {
      score += Math.log10(p);
    } else {
      score += Math.log10(1 - p);
    }
  }
  return score;
}

function computeBinomialDistribution(n: number, p: number) {
  const pmf: number[] = new Array(n + 1).fill(0);
  const q = 1 - p;

  if (p <= 0) {
    pmf[0] = 1;
  } else if (p >= 1) {
    pmf[n] = 1;
  } else {
    pmf[0] = Math.pow(q, n);
    for (let k = 0; k < n; k += 1) {
      pmf[k + 1] = pmf[k] * ((n - k) / (k + 1)) * (p / q);
    }
  }

  return pmf.map((prob, k) => ({
    adsCount: k,
    probabilityPct: Number((prob * 100).toFixed(2)),
    probability: prob,
  }));
}

export default function App() {
  const categories = schemaData.categories;

  const trainRecords = useMemo(() => parseRows(trainRowsRaw as number[][]), []);
  const testRecords = useMemo(() => parseRows(testRowsRaw as number[][]), []);

  // Fit both stories strictly on the 900 simulated training rows
  const modelSummary = useMemo(() => {
    const baselineProb =
      trainRecords.reduce((acc, r) => acc + r.adShown, 0) / trainRecords.length;

    const mleWeights = fitLogisticMLE(trainRecords);

    const trainOutcomes = trainRecords.map((r) => r.adShown);
    const baselineTrainProbs = trainRecords.map(() => baselineProb);
    const logisticTrainProbs = trainRecords.map((r) =>
      sigmoid(dotProduct(mleWeights, encodeFeatures(r)))
    );

    const baselineTrainScore = computeLog10Score(baselineTrainProbs, trainOutcomes);
    const logisticTrainScore = computeLog10Score(logisticTrainProbs, trainOutcomes);

    // Time-of-day empirical vs predicted averages on training data
    const timeOfDaySummary = categories.timeOfDay.map((label, idx) => {
      const subset = trainRecords.filter((r) => r.timeOfDayIndex === idx);
      const commercialSubset = subset.filter(
        (r) => r.platformIndex === 1 && r.adPolicyIndex !== 2
      );
      const observedAllPct =
        subset.length > 0
          ? (subset.reduce((s, r) => s + r.adShown, 0) / subset.length) * 100
          : 0;
      const observedFastPct =
        commercialSubset.length > 0
          ? (commercialSubset.reduce((s, r) => s + r.adShown, 0) /
              commercialSubset.length) *
            100
          : 0;
      return {
        shortLabel: label.split(' (')[0],
        fullLabel: label,
        observedAllPct: Number(observedAllPct.toFixed(1)),
        observedFastPct: Number(observedFastPct.toFixed(1)),
      };
    });

    const parameterRows: ParameterInfo[] = [
      {
        name: 'Intercept (Baseline Setup)',
        group: 'Baseline',
        value: mleWeights[0],
        reference: 'Morning, Cable/Satellite, Standard Cap, Italy, General',
      },
      ...categories.timeOfDay.slice(1).map((name, idx) => ({
        name,
        group: 'Time of Day',
        value: mleWeights[1 + idx],
        reference: `vs. ${categories.timeOfDay[0]}`,
      })),
      ...categories.platform.slice(1).map((name, idx) => ({
        name,
        group: 'Broadcasting Platform',
        value: mleWeights[5 + idx],
        reference: `vs. ${categories.platform[0]}`,
      })),
      ...categories.adPolicy.slice(1).map((name, idx) => ({
        name,
        group: 'Ad Policy',
        value: mleWeights[8 + idx],
        reference: `vs. ${categories.adPolicy[0]}`,
      })),
      ...categories.country.slice(1).map((name, idx) => ({
        name,
        group: 'Country',
        value: mleWeights[10 + idx],
        reference: `vs. ${categories.country[0]}`,
      })),
      ...categories.channel.slice(1).map((name, idx) => ({
        name,
        group: 'TV Channel',
        value: mleWeights[13 + idx],
        reference: `vs. ${categories.channel[0]}`,
      })),
    ];

    return {
      baselineProb,
      mleWeights,
      baselineTrainScore,
      logisticTrainScore,
      timeOfDaySummary,
      parameterRows,
    };
  }, [trainRecords, categories]);

  // Locked test set state: starts locked and can be opened once
  const [testSetOpened, setTestSetOpened] = useState(false);

  const testEvaluation = useMemo(() => {
    const testOutcomes = testRecords.map((r) => r.adShown);
    const baselineTestProbs = testRecords.map(() => modelSummary.baselineProb);
    const logisticTestProbs = testRecords.map((r) =>
      sigmoid(dotProduct(modelSummary.mleWeights, encodeFeatures(r)))
    );

    const baselineTestScore = computeLog10Score(baselineTestProbs, testOutcomes);
    const logisticTestScore = computeLog10Score(logisticTestProbs, testOutcomes);

    // 5 probability bins for calibration check on the 100 locked test rows
    const binBounds = [
      { label: '0%–20%', min: 0.0, max: 0.2 },
      { label: '20%–40%', min: 0.2, max: 0.4 },
      { label: '40%–60%', min: 0.4, max: 0.6 },
      { label: '60%–80%', min: 0.6, max: 0.8 },
      { label: '80%–100%', min: 0.8, max: 1.0001 },
    ];

    const bins: CalibrationBin[] = [];
    for (const b of binBounds) {
      const items = testRecords
        .map((r, idx) => ({
          pred: logisticTestProbs[idx],
          obs: r.adShown,
        }))
        .filter((item) => item.pred >= b.min && item.pred < b.max);

      if (items.length > 0) {
        const meanPred =
          items.reduce((s, item) => s + item.pred, 0) / items.length;
        const meanObs =
          items.reduce((s, item) => s + item.obs, 0) / items.length;
        bins.push({
          binLabel: b.label,
          count: items.length,
          meanPredicted: Number((meanPred * 100).toFixed(1)),
          meanObserved: Number((meanObs * 100).toFixed(1)),
          idealLine: Number((meanPred * 100).toFixed(1)),
          gap: Math.abs(meanPred - meanObs),
        });
      }
    }

    const averageGap =
      bins.reduce((s, b) => s + b.gap, 0) / Math.max(1, bins.length);

    const overallMeanPred =
      logisticTestProbs.reduce((s, p) => s + p, 0) / logisticTestProbs.length;
    const overallMeanObs =
      testOutcomes.reduce((s, y) => s + y, 0) / testOutcomes.length;
    const signedDiff = overallMeanPred - overallMeanObs;

    let calibrationVerdict: 'calibrated' | 'overconfident' | 'underconfident' =
      'calibrated';
    if (averageGap >= 0.06) {
      calibrationVerdict = signedDiff > 0 ? 'overconfident' : 'underconfident';
    }

    return {
      baselineTestScore,
      logisticTestScore,
      bins,
      averageGap,
      overallMeanPred,
      overallMeanObs,
      calibrationVerdict,
    };
  }, [testRecords, modelSummary]);

  // Interactive simulator controls
  const [timeOfDayIndex, setTimeOfDayIndex] = useState(3); // Dinner / Prime
  const [platformIndex, setPlatformIndex] = useState(0); // Cable / Satellite
  const [adPolicyIndex, setAdPolicyIndex] = useState(0); // Standard Commercial Cap
  const [countryIndex, setCountryIndex] = useState(0); // Italy
  const [channelIndex, setChannelIndex] = useState(0); // General Entertainment
  const [numTurnOns, setNumTurnOns] = useState(10);

  const selectedFeatures = useMemo(
    () =>
      encodeFeatures({
        timeOfDayIndex,
        platformIndex,
        adPolicyIndex,
        countryIndex,
        channelIndex,
      }),
    [timeOfDayIndex, platformIndex, adPolicyIndex, countryIndex, channelIndex]
  );

  const logOddsSum = useMemo(
    () => dotProduct(modelSummary.mleWeights, selectedFeatures),
    [modelSummary.mleWeights, selectedFeatures]
  );

  const singleTurnOnProb = useMemo(() => sigmoid(logOddsSum), [logOddsSum]);

  const binomialData = useMemo(
    () => computeBinomialDistribution(numTurnOns, singleTurnOnProb),
    [numTurnOns, singleTurnOnProb]
  );

  const expectedAds = numTurnOns * singleTurnOnProb;
  const probAtLeastOne = 1 - Math.pow(1 - singleTurnOnProb, numTurnOns);
  const probMajority = binomialData
    .filter((d) => d.adsCount > numTurnOns / 2)
    .reduce((s, d) => s + d.probability, 0);

  return (
    <main className="app-container">
      {/* Header & Required Data Source Line */}
      <header className="hero-card">
        <div className="badge-row">
          <span className="course-badge">
            <FaTv aria-hidden="true" /> Stanford Probability for AI — Final Project
          </span>
          <span className="sim-badge">
            SIMULATED DATA (900 Training + 100 Locked Test)
          </span>
        </div>
        <h1>Will Your TV Show an Ad Within 20 Seconds of Turning It On?</h1>
        <p>
          Predicting single-turn-on startup advertisement probability with a{' '}
          <strong>Bernoulli</strong> logistic regression story and total startup ad
          counts over <em>n</em> turn-ons with a <strong>Binomial(n, p)</strong>{' '}
          story.
        </p>
        <div className="data-citation-bar" role="note">
          <strong>Data:</strong> Simulated dataset of 1,000 synthetic TV turn-on
          events (900 training rows and 100 locked test rows) generated specifically
          for this project and labeled &ldquo;simulated&rdquo; across all files;
          no external real-world dataset was used.
        </div>
      </header>

      {/* Section 1: Question, Guess Before Looking & Probabilistic Story */}
      <section className="section-card" aria-labelledby="story-heading">
        <h2 id="story-heading">
          1. The Question, Guess Before Looking &amp; Probabilistic Story
        </h2>

        <div className="two-col-grid">
          <div className="story-box">
            <h3>My Question</h3>
            <p>
              Given a TV&rsquo;s <strong>time of day</strong>,{' '}
              <strong>broadcasting platform</strong>, <strong>ad policy</strong>,{' '}
              <strong>country</strong>, and <strong>channel</strong>, what is the
              probability <em>p</em> of seeing an advertisement in the first 20
              seconds after switching it on, and how many ads <em>Y</em> will
              appear across <em>n</em> turn-ons?
            </p>
            <h3>My Guess Before Looking</h3>
            <p>
              Ad probability stays moderate during the day and jumps above{' '}
              <strong>80%</strong> from <strong>12:00 to 15:00</strong> and from{' '}
              <strong>18:00 to 22:00</strong>, because many people turn their TVs
              on when having lunch or dinner.
            </p>
          </div>

          <div className="story-box">
            <h3>The Model (A Probabilistic Story with Parameters)</h3>
            <p>
              <strong>Single turn-on story (Bernoulli + Logistic Regression):</strong>{' '}
              Each time you switch the TV on, seeing an ad in the first 20 seconds
              is a <strong>Bernoulli(p)</strong> trial (1 = ad shown, 0 = no ad). We
              compare a 1-parameter constant story against a 17-parameter 5-factor
              logistic regression story:
            </p>
            <code className="formula-pill">
              p = σ(w₀ + w_time + w_platform + w_policy + w_country + w_channel)
            </code>
            <p>
              <strong>Repeated turn-ons story (Binomial):</strong> Turning the TV on{' '}
              <em>n</em> independent times under the same setup yields a total ad
              count <strong>Y ~ Binomial(n, p)</strong>.
            </p>
            <code className="formula-pill">
              P(Y = k) = C(n, k) · p^k · (1 − p)^(n − k), &nbsp; E[Y] = n · p
            </code>
          </div>
        </div>
      </section>

      {/* Section 2: Interactive TV Setup & Binomial(n, p) Predictor */}
      <section className="section-card" aria-labelledby="simulator-heading">
        <h2 id="simulator-heading">
          2. Interactive Predictor: Single Turn-On p &amp; Binomial(n, p) Count
        </h2>
        <p>
          Choose a TV setup and number of turn-ons <em>n</em> (or click a preset
          scenario) to compute <em>p</em> from the MLE-fitted logistic regression
          parameters and see the full <strong>Binomial(n, p)</strong> distribution.
        </p>

        <div className="preset-row" role="group" aria-label="Preset TV viewing scenarios">
          <button
            type="button"
            className="preset-btn"
            onClick={() => {
              setTimeOfDayIndex(1);
              setPlatformIndex(1);
              setAdPolicyIndex(1);
              setCountryIndex(1);
              setChannelIndex(1);
            }}
          >
            Preset: Lunch FAST Stream (US Sports)
          </button>
          <button
            type="button"
            className="preset-btn"
            onClick={() => {
              setTimeOfDayIndex(3);
              setPlatformIndex(0);
              setAdPolicyIndex(0);
              setCountryIndex(0);
              setChannelIndex(0);
            }}
          >
            Preset: Dinner Cable TV (Italy General)
          </button>
          <button
            type="button"
            className="preset-btn"
            onClick={() => {
              setTimeOfDayIndex(0);
              setPlatformIndex(0);
              setAdPolicyIndex(0);
              setCountryIndex(0);
              setChannelIndex(0);
            }}
          >
            Preset: Morning Daytime (Italy Cable)
          </button>
          <button
            type="button"
            className="preset-btn"
            onClick={() => {
              setTimeOfDayIndex(3);
              setPlatformIndex(3);
              setAdPolicyIndex(2);
              setCountryIndex(3);
              setChannelIndex(4);
            }}
          >
            Preset: Dinner Public TV (Germany Strict)
          </button>
        </div>

        <div className="controls-grid">
          <div className="control-group">
            <label htmlFor="select-time">Time of Day</label>
            <select
              id="select-time"
              value={timeOfDayIndex}
              onChange={(e) => setTimeOfDayIndex(Number(e.target.value))}
            >
              {categories.timeOfDay.map((label, idx) => (
                <option key={label} value={idx}>
                  {label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <label htmlFor="select-platform">Broadcasting Platform</label>
            <select
              id="select-platform"
              value={platformIndex}
              onChange={(e) => setPlatformIndex(Number(e.target.value))}
            >
              {categories.platform.map((label, idx) => (
                <option key={label} value={idx}>
                  {label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <label htmlFor="select-policy">Ad Policy</label>
            <select
              id="select-policy"
              value={adPolicyIndex}
              onChange={(e) => setAdPolicyIndex(Number(e.target.value))}
            >
              {categories.adPolicy.map((label, idx) => (
                <option key={label} value={idx}>
                  {label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <label htmlFor="select-country">Country</label>
            <select
              id="select-country"
              value={countryIndex}
              onChange={(e) => setCountryIndex(Number(e.target.value))}
            >
              {categories.country.map((label, idx) => (
                <option key={label} value={idx}>
                  {label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <label htmlFor="select-channel">TV Channel Selected</label>
            <select
              id="select-channel"
              value={channelIndex}
              onChange={(e) => setChannelIndex(Number(e.target.value))}
            >
              {categories.channel.map((label, idx) => (
                <option key={label} value={idx}>
                  {label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <label htmlFor="input-trials">Number of TV Turn-Ons (n = {numTurnOns})</label>
            <input
              id="input-trials"
              type="number"
              min={1}
              max={40}
              value={numTurnOns}
              onChange={(e) => {
                const val = Math.max(1, Math.min(40, Number(e.target.value) || 1));
                setNumTurnOns(val);
              }}
            />
            <input
              aria-label="Slider for number of TV turn-ons n"
              type="range"
              min={1}
              max={40}
              value={numTurnOns}
              onChange={(e) => setNumTurnOns(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="metrics-grid">
          <div className="metric-tile highlight">
            <div className="metric-label">Predicted Single-Turn-On P(X = 1)</div>
            <div className="metric-value">{(singleTurnOnProb * 100).toFixed(1)}%</div>
            <div className="metric-sub">
              Log-odds sum z = {logOddsSum.toFixed(2)} (Baseline 1-param p₀ ={' '}
              {(modelSummary.baselineProb * 100).toFixed(1)}%)
            </div>
          </div>

          <div className="metric-tile">
            <div className="metric-label">
              Expected Ads in {numTurnOns} Turn-Ons E[Y]
            </div>
            <div className="metric-value">{expectedAds.toFixed(2)} ads</div>
            <div className="metric-sub">Binomial(n = {numTurnOns}, p = {singleTurnOnProb.toFixed(3)})</div>
          </div>

          <div className="metric-tile">
            <div className="metric-label">At Least 1 Ad P(Y ≥ 1)</div>
            <div className="metric-value">{(probAtLeastOne * 100).toFixed(1)}%</div>
            <div className="metric-sub">
              More than half ({'>'} {(numTurnOns / 2).toFixed(1)}):{' '}
              {(probMajority * 100).toFixed(1)}%
            </div>
          </div>
        </div>

        <figure
          className="chart-figure"
          role="img"
          aria-label={`Binomial probability distribution for ${numTurnOns} TV turn-ons with single-turn-on probability ${(
            singleTurnOnProb * 100
          ).toFixed(1)} percent`}
        >
          <figcaption className="chart-caption">
            Binomial(n = {numTurnOns}, p = {singleTurnOnProb.toFixed(3)}) Distribution
            of Total Startup Ads Y (Simulated Model)
          </figcaption>
          <div style={{ width: '100%', height: 350 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={binomialData}
                margin={{ top: 16, right: 24, left: 24, bottom: 38 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                <XAxis
                  dataKey="adsCount"
                  tick={{ fontSize: 16, fill: '#0f172a' }}
                  label={{
                    value: 'Number of Startup Ads Observed (k out of n turn-ons)',
                    position: 'insideBottom',
                    offset: -22,
                    fontSize: 16,
                    fill: '#0f172a',
                  }}
                />
                <YAxis
                  width={68}
                  tick={{ fontSize: 16, fill: '#0f172a' }}
                  label={{
                    value: 'Probability (%)',
                    angle: -90,
                    position: 'insideLeft',
                    style: { textAnchor: 'middle', fontSize: 16, fill: '#0f172a' },
                  }}
                />
                <Tooltip
                  contentStyle={{ fontSize: '16px', borderColor: '#64748b' }}
                  formatter={(value: number) => [`${value}%`, 'P(Y = k)']}
                  labelFormatter={(k) => `k = ${k} startup ads`}
                />
                <Bar dataKey="probabilityPct" fill="#1d4ed8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </figure>
      </section>

      {/* Section 3: MLE Training Results & Checking Your Guess */}
      <section className="section-card" aria-labelledby="training-heading">
        <h2 id="training-heading">
          3. MLE Training Results (900 Simulated Rows) &amp; Checking Your Guess
        </h2>
        <p>
          Using Maximum Likelihood Estimation (MLE) on the 900 simulated training
          rows, we compare the 1-parameter constant Bernoulli story against the
          17-parameter 5-factor logistic regression story using the{' '}
          <strong>log₁₀ likelihood score</strong> (higher is better).
        </p>

        <div className="metrics-grid">
          <div className="metric-tile">
            <div className="metric-label">
              1-Parameter Constant Baseline Score (Train)
            </div>
            <div className="metric-value">
              {modelSummary.baselineTrainScore.toFixed(2)}
            </div>
            <div className="metric-sub">
              Constant p₀ = {(modelSummary.baselineProb * 100).toFixed(1)}% across
              all 900 simulated rows
            </div>
          </div>

          <div className="metric-tile highlight">
            <div className="metric-label">
              5-Factor Logistic Regression Score (Train)
            </div>
            <div className="metric-value">
              {modelSummary.logisticTrainScore.toFixed(2)}
            </div>
            <div className="metric-sub">
              Score gain: +
              {(
                modelSummary.logisticTrainScore - modelSummary.baselineTrainScore
              ).toFixed(2)}{' '}
              log₁₀ units (higher is better)
            </div>
          </div>
        </div>

        <figure
          className="chart-figure"
          role="img"
          aria-label="Bar chart comparing startup ad rates by time of day across all platforms versus commercial FAST streaming on the 900 simulated training rows"
        >
          <figcaption className="chart-caption">
            Testing Your Guess: Startup Ad Rate (%) by Time of Day (Simulated
            Training Set, n = 900)
          </figcaption>
          <div style={{ width: '100%', height: 370 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={modelSummary.timeOfDaySummary}
                margin={{ top: 12, right: 24, left: 24, bottom: 38 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                <XAxis
                  dataKey="shortLabel"
                  tick={{ fontSize: 16, fill: '#0f172a' }}
                  label={{
                    value: 'Time of Day Window',
                    position: 'insideBottom',
                    offset: -22,
                    fontSize: 16,
                    fill: '#0f172a',
                  }}
                />
                <YAxis
                  width={68}
                  domain={[0, 100]}
                  tick={{ fontSize: 16, fill: '#0f172a' }}
                  label={{
                    value: 'Ad Rate (%)',
                    angle: -90,
                    position: 'insideLeft',
                    style: { textAnchor: 'middle', fontSize: 16, fill: '#0f172a' },
                  }}
                />
                <Tooltip contentStyle={{ fontSize: '16px', borderColor: '#64748b' }} />
                <Legend
                  verticalAlign="top"
                  wrapperStyle={{ fontSize: '16px', paddingBottom: '12px' }}
                />
                <ReferenceLine
                  y={80}
                  stroke="#b45309"
                  strokeDasharray="5 5"
                  label={{
                    value: '80% Guess',
                    position: 'insideTopRight',
                    fill: '#78350f',
                    fontSize: 16,
                  }}
                />
                <Bar
                  name="All Platforms Combined (%)"
                  dataKey="observedAllPct"
                  fill="#64748b"
                  radius={[4, 4, 0, 0]}
                />
                <Bar
                  name="FAST Ad-Supported Commercial (%)"
                  dataKey="observedFastPct"
                  fill="#1d4ed8"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </figure>

        <p>
          <strong>What this shows about your guess:</strong> Your mealtime insight
          holds up clearly in the simulated data—ad rates jump sharply at{' '}
          <strong>Lunch (12:00–15:00)</strong> and{' '}
          <strong>Dinner / Prime (18:00–22:00)</strong>, exceeding 80% on
          commercial setups, while public broadcasters and strict-policy setups
          pull the all-platform average down.
        </p>

        <div className="table-wrapper">
          <table className="data-table">
            <caption>
              <strong>
                MLE-Estimated Parameters (Log-Odds Weights on 900 Simulated Training
                Rows)
              </strong>
            </caption>
            <thead>
              <tr>
                <th>Factor Group</th>
                <th>Parameter Name</th>
                <th>Comparison Baseline</th>
                <th>MLE Parameter Value</th>
              </tr>
            </thead>
            <tbody>
              {modelSummary.parameterRows.map((row) => (
                <tr key={`${row.group}-${row.name}`}>
                  <td>{row.group}</td>
                  <td>
                    <strong>{row.name}</strong>
                  </td>
                  <td>{row.reference}</td>
                  <td>
                    {row.value >= 0 ? `+${row.value.toFixed(3)}` : row.value.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Section 4: Locked Test Set (100 Simulated Rows — Open Once) */}
      <section className="section-card" aria-labelledby="test-heading">
        <h2 id="test-heading">
          4. Locked Test Set Evaluation (100 Simulated Rows — Open Once)
        </h2>

        {!testSetOpened ? (
          <div className="locked-box">
            <p>
              <strong>Status: Locked.</strong> 100 simulated TV turn-on rows were
              locked away before fitting any parameters. Open the locked test set
              once at the end to check out-of-sample <strong>log₁₀ likelihood score</strong>{' '}
              and calibration <strong>average gap</strong>.
            </p>
            <button
              type="button"
              className="primary-btn"
              onClick={() => setTestSetOpened(true)}
            >
              <FaLock aria-hidden="true" /> Open Locked Test Set Once (100 Simulated
              Rows)
            </button>
          </div>
        ) : (
          <div>
            <p>
              <FaLockOpen aria-hidden="true" />{' '}
              <strong>Locked Test Set Opened Once (100 Simulated Rows):</strong> Here
              is how the training-fitted parameters perform on the 100 unseen test
              events.
            </p>

            <div className="metrics-grid">
              <div className="metric-tile">
                <div className="metric-label">
                  1-Parameter Constant Baseline Score (Locked Test)
                </div>
                <div className="metric-value">
                  {testEvaluation.baselineTestScore.toFixed(2)}
                </div>
                <div className="metric-sub">
                  {(testEvaluation.baselineTestScore / testRecords.length).toFixed(3)}{' '}
                  per turn-on (higher is better)
                </div>
              </div>

              <div className="metric-tile highlight">
                <div className="metric-label">
                  5-Factor Logistic Regression Score (Locked Test)
                </div>
                <div className="metric-value">
                  {testEvaluation.logisticTestScore.toFixed(2)}
                </div>
                <div className="metric-sub">
                  Score gain: +
                  {(
                    testEvaluation.logisticTestScore -
                    testEvaluation.baselineTestScore
                  ).toFixed(2)}{' '}
                  log₁₀ units over baseline
                </div>
              </div>

              <div className="metric-tile">
                <div className="metric-label">Calibration Average Gap</div>
                <div className="metric-value">
                  {(testEvaluation.averageGap * 100).toFixed(1)}%
                </div>
                <div className="metric-sub">
                  Model status:{' '}
                  <span
                    className={`status-pill status-${testEvaluation.calibrationVerdict}`}
                  >
                    {testEvaluation.calibrationVerdict}
                  </span>
                </div>
              </div>
            </div>

            <figure
              className="chart-figure"
              role="img"
              aria-label="Calibration chart comparing predicted startup ad probability against actual observed ad frequency on the 100 locked test rows"
            >
              <figcaption className="chart-caption">
                Locked Test Set Calibration Check: Predicted vs. Observed Ad Rate
                (Average Gap = {(testEvaluation.averageGap * 100).toFixed(1)}%)
              </figcaption>
              <div style={{ width: '100%', height: 370 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart
                    data={testEvaluation.bins}
                    margin={{ top: 12, right: 24, left: 24, bottom: 38 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                    <XAxis
                      dataKey="binLabel"
                      tick={{ fontSize: 16, fill: '#0f172a' }}
                      label={{
                        value: 'Predicted Probability Bin',
                        position: 'insideBottom',
                        offset: -22,
                        fontSize: 16,
                        fill: '#0f172a',
                      }}
                    />
                    <YAxis
                      width={68}
                      domain={[0, 100]}
                      tick={{ fontSize: 16, fill: '#0f172a' }}
                      label={{
                        value: 'Ad Rate (%)',
                        angle: -90,
                        position: 'insideLeft',
                        style: { textAnchor: 'middle', fontSize: 16, fill: '#0f172a' },
                      }}
                    />
                    <Tooltip
                      contentStyle={{ fontSize: '16px', borderColor: '#64748b' }}
                    />
                    <Legend
                      verticalAlign="top"
                      wrapperStyle={{ fontSize: '16px', paddingBottom: '12px' }}
                    />
                    <Bar
                      name="Observed Ad Frequency (%)"
                      dataKey="meanObserved"
                      fill="#1d4ed8"
                      radius={[4, 4, 0, 0]}
                    />
                    <Line
                      type="monotone"
                      name="Mean Predicted Probability (%)"
                      dataKey="meanPredicted"
                      stroke="#b45309"
                      strokeWidth={3}
                      dot={{ r: 6 }}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </figure>
          </div>
        )}
      </section>

      {/* Section 5: Running Record of Decisions & AI Use */}
      <section className="section-card" aria-labelledby="notes-heading">
        <h2 id="notes-heading">
          <FaCheckCircle aria-hidden="true" /> 5. Record of What I Decided vs. What AI
          Did
        </h2>
        <div className="two-col-grid">
          <div className="story-box">
            <h3>What I Decided</h3>
            <ul className="notes-list">
              <li>
                <strong>Question (1A):</strong> Predict single-turn-on startup ad
                probability from time of day, channel, country, ad policy, and
                platform, and predict total ad count over <em>n</em> turn-ons.
              </li>
              <li>
                <strong>Guess before looking:</strong> Ad probability stays
                moderate during the day and jumps above 80% during lunch
                (12:00–15:00) and dinner/prime (18:00–22:00).
              </li>
              <li>
                <strong>Model (3C):</strong> Compare a 1-parameter constant
                Bernoulli baseline against a 5-factor logistic regression story via{' '}
                log₁₀ likelihood score, then feed <em>p</em> into Binomial(n, p).
              </li>
              <li>
                <strong>Locked test set:</strong> Simulate 1,000 TV turn-ons, lock
                100 rows in the test set, and fit MLE on the remaining 900 training
                rows.
              </li>
            </ul>
          </div>

          <div className="story-box">
            <h3>What AI Did</h3>
            <ul className="notes-list">
              <li>
                Read the starter bundle rules and offered structured options for the
                question, guess, model story, and test split.
              </li>
              <li>
                Generated the 1,000-row simulated dataset (900 training + 100
                locked test) labeled &ldquo;simulated&rdquo; across all files.
              </li>
              <li>
                Implemented MLE logistic regression, log₁₀ likelihood score
                comparison, calibration average gap, and Binomial(n, p) charts in{' '}
                <code>App.tsx</code>.
              </li>
            </ul>
          </div>
        </div>
      </section>
    </main>
  );
}