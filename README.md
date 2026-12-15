# β-STEER

**Support-aware and Safety-constrained Sequential β-lactam Treatment Policy Calculator**

β-STEER is a browser-based research tool designed to evaluate individualized β-lactam treatment de-escalation strategies in critically ill patients.

The calculator reconstructs a patient's clinical and treatment state at a selected reassessment time and generates support-aware, physiologically constrained policy recommendations. It incorporates behavioural support, physiological safety, out-of-distribution (OOD) detection, and model uncertainty to determine whether a recommendation can be provided.

**Web application:** https://mpu-li-omicslab.github.io/beta_STEER_web/

## 1. What Can β-STEER Do?

β-STEER provides the following functions:

- **Patient-level assessment:** Evaluate individual patients using their current treatment regimen, baseline characteristics, and longitudinal ICU measurements.
- **Sequential assessment:** Assess treatment decisions at predefined time points (24, 48, 72, 96, 120, 144, and 168 hours after antibiotic initiation).
- **Treatment policy recommendations:** Identify supported options for maintaining, narrowing, or discontinuing antibacterial treatment.
- **Behavioural support assessment:** Evaluate whether candidate actions are adequately supported by observed clinical practice.
- **Physiological safety assessment:** Screen candidate actions using model-based physiological safety estimates.
- **OOD and uncertainty assessment:** Identify states that differ from the model's reference distribution or have substantial predictive uncertainty.
- **Set-valued recommendations and abstention:** Provide multiple eligible actions without forcing a single choice, or abstain when the available evidence does not support a recommendation.
- **Result auditing:** Display candidate-action diagnostics and export assessment results as a JSON file.

## 2. How to Use β-STEER

### Step 1. Open the Web Application

Visit:

https://mpu-li-omicslab.github.io/beta_STEER_web/

No software installation or account registration is required.

### Step 2. Enter Current Patient Information

Complete the patient assessment form using information available at the selected reassessment time.

The input fields cover:

- Decision time after antibiotic initiation.
- Demographic and baseline characteristics.
- Current β-lactam identity and antibacterial regimen.
- β-lactam spectrum burden (modified ASI).
- Number of active antibacterials and β-lactams.
- Additional antimicrobial coverage.
- Comorbidities and relevant clinical history.
- Treatment-regimen changes and treatment-state information.

Use generic drug names. For combination regimens, separate drug names using the pipe character (`|`).

Example:

`piperacillin_tazobactam|vancomycin`

Optional fields can remain unknown when information is unavailable.

### Step 3. Prepare and Upload the ICU Timeline CSV

Download the CSV template from the web application:

[Download Timeline CSV Template](https://github.com/MPU-Li-OmicsLab/beta_STEER_web/blob/main/data/betaSTEER_timeline_template.csv)

The CSV must contain exactly three columns:

| Column | Description | Example |
|---|---|---|
| `time_from_t0_hours` | Measurement time relative to antibiotic initiation | 47 |
| `measurement` | Clinical measurement name | Mean arterial pressure |
| `value` | Numeric measurement value in the study's harmonized units | 74 |

Each row represents one clinical measurement.

The timeline can include:

- **Vital signs and oxygenation:** Heart rate, blood pressure, respiratory rate, SpO₂, temperature, FiO₂, PaO₂ and arterial pH.
- **Laboratory measurements:** Lactate, creatinine, BUN, electrolytes, haemoglobin, platelets, WBC, albumin, bilirubin, CRP and coagulation measurements.
- **Clinical scores and organ support:** SOFA, SOFA2, SIRS, NEWS, GCS, urine output, mechanical ventilation, HFNC, NIV, RRT and ECMO.
- **Vasoactive support:** Vasopressor use and relevant vasoactive medication doses.

Use the exact measurement names recognised by the calculator, as provided in the downloadable CSV template.

**Important input rules:**
- All measurement times must be expressed in hours after antibiotic initiation.
- Use one row per measurement.
- Include only information available at or before the selected decision time.
- Future measurements are automatically excluded.
- The latest available measurement at or before the selected decision time is used.
- Do not invent or impute unavailable clinical values manually.
- At least one eligible dynamic clinical measurement must be available.

Upload the completed CSV using the timeline upload section.

### Step 4. Generate a Recommendation

After completing the patient information and uploading the timeline:

1. Check that the selected decision time and current treatment regimen are correct.
2. Click **Get β-STEER recommendation**.
3. Wait for the frozen model runtime to complete the assessment.
4. Review the recommendation and associated safety and support diagnostics.

### Step 5. Interpret the Results

β-STEER uses the following action hierarchy:

| Action | Treatment strategy |
|---|---|
| A0 | Maintain the current antibacterial regimen |
| A1 | Remove companion or non-β-lactam coverage while retaining the β-lactam backbone |
| A2 | Narrow the β-lactam spectrum |
| A3 | Discontinue β-lactam therapy while other antibacterials may remain |
| A4 | Discontinue all systemic antibacterials represented by the study ontology |
| A5 | Rescue, escalation or other treatment action |
| Ø | Abstain or provide set-valued assistance |

The calculator may return one of the following recommendation modes:

- **Single action – Confident:** One robust action remains after the applicable support and safety assessments.
- **Single action – Review required:** One robust action remains, but an operational rollback advisory indicates that additional review is warranted.
- **Set-valued assist:** Multiple robust actions remain. The calculator presents the eligible options without forcing a single treatment choice.
- **Abstain:** No action satisfies the applicable support, physiological safety, OOD and uncertainty criteria.

The results page also provides candidate-action comparisons and technical diagnostics, including:

- Behaviour-policy and backbone-policy probabilities.
- Action support and safe-set eligibility.
- Robust action set.
- Q-value uncertainty.
- SOFA worsening-risk estimates.
- Rollback-risk advisory.
- OOD distance and threshold.
- Policy entropy and reason codes.

### Step 6. Export Assessment Results

Click **Download result audit JSON** to export the assessment results and associated diagnostic information for documentation and further research analysis.

## 3. Important Notes

- β-STEER is intended for research use only.
- It is an observational research model, not an autonomous clinical decision-support system.
- Recommendations must not replace clinician judgment, antimicrobial stewardship review, or institutional treatment protocols.
- Model-based safety contrasts should not be interpreted as causal treatment effects.
- The browser implementation uses a reproducible 64-draw uncertainty calculation. Results close to uncertainty thresholds should receive additional review.
- Patient inputs are processed locally within the browser and are not transmitted to a remote server. Do not enter direct patient identifiers.

**β-STEER | Sequential β-lactam Treatment Policy Calculator**
