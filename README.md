# What the Teacher Knows

Probe-based knowledge distillation for fair LLM-based clinical ICD coding

Clinical coding translates the diagnoses in a patient's medical record into ICD codes, which are used for reimbursement, patient care, research and population health statistics. Codes can be missed or assigned incorrectly, and both manual and automated coding can be less reliable for some patient groups than others. In this research project I ask whether the hidden states of a large language model can improve automated coding and support fairness adjustments.

The paper is in preparation, so the code may still change. The method and results are also explained on the [project page](https://what-the-teacher-knows-probe-based.vercel.app).

## Approach

I predict the 50 most frequent ICD-10 diagnosis codes from 122,235 MIMIC-IV hospital admissions.

Each discharge summary is passed once through a frozen Qwen2.5-32B-Instruct teacher, and I record its hidden states. I fit one linear probe per ICD-10 code to those states, which gives a probability for every code. A ModernBERT-base student with 149 million parameters then reads the discharge summary directly and is trained on the probe probabilities and the recorded codes.

I apply four fairness constraints (demographic parity, equal opportunity, F1 disparity and a minimum recall floor) across race, insurance, age and language. Each constraint is applied at three points: to the probe decisions before the student is trained, to the decisions the student learns from during training, and to the trained student's decisions.

## Main findings

- The probes did not assign the recorded codes more reliably than prompting the teacher directly.
- A student trained on the recorded codes alone performed as well as the student that also learned from the probes (micro-F1 0.693 and 0.691). The probe probabilities therefore added no predictive value beyond the recorded codes.
- The constraints that limit the difference between patient groups were met for at most 10 of the 50 codes under race, insurance and age, even on the admissions used to fit them, and for fewer on held-out admissions.
- Where a constraint was applied determined whether the patient group coded least reliably was left better or worse off. Fitting per-group decision thresholds usually made coding less reliable for that group, while training the student on the constrained decisions usually made it more reliable.
- All results measure agreement with the recorded codes. A model that correctly identifies a diagnosis a coder missed is still counted as wrong, so a better score does not show that a model describes a patient's diagnoses better than the original coding.

## Data

The cohort uses MIMIC-IV v3.1 and MIMIC-IV-Note. Both require credentialed PhysioNet access.

No patient data, discharge summaries, hidden states, model weights or predictions are included in this repository. The only data file is `data/codes_top50.json`, which lists the 50 ICD-10 codes and their official titles.

## Setup

Create the environment:

```bash
conda env create -f environment.yml
conda activate probe-kd-icd
```

Create a local path file and edit it for your system:

```bash
cp scripts/paths.local.sh.example scripts/paths.local.sh
source scripts/paths.local.sh
```

The scripts are in `src/`.

## PLM-CA and OxonFair

The PLM-CA baseline is based on [explainable-medical-coding](https://github.com/JoakimEdin/explainable-medical-coding). The PLM-ICD baseline uses code from [PLM-ICD](https://github.com/MiuLab/PLM-ICD). The fairness constraints are fitted with [OxonFair](https://github.com/oxfordinternetinstitute/oxonfair).
