# Test Scenarios & Conversational Flows

<!-- GENERATED FILE - do not edit by hand. -->
<!-- Regenerate with: python -m scripts.capture_scenarios (uses live API quota) -->

_Captured 2026-07-22T22:19:46 against the live Groq API (llama-3.3-70b-versatile)._

Every transcript below is real output from an actual session -- no figures
in this document are hand-written.

---

## Final Shortlist

| Rank | Δ | Candidate | Score | Verdict |
|---|---|---|---|---|
| 1 | - | Victor Stone | 100.0% | Strong Hire |
| 2 | ▼ -1 | Bob Jones | 80.0% | Borderline |
| 3 | ▲ +1 | Hannah Abbott | 60.0% | No Hire |
| 4 | ▼ -2 | Julia Roberts | 20.0% | No Hire |
| 5 | ▼ -2 | Arthur Dent | 20.0% | No Hire |

---

## Flow 1: Initial JD Parsing & Candidate Ranking

### Input

```text
Job Description: Senior Backend Engineer
Must have 5+ years of experience with Python and REST APIs.
Nice to have knowledge of Kubernetes and Go.
```

### Output

### Job Profile Matching Report

#### Extracted Job Requirements
- **Must Have:** Python, REST APIs, 5+ years experience
- **Nice To Have:** Kubernetes, Go

#### Top Candidates Ranking
| Rank | Change | Name | Score | Core Strengths | Key Gaps |
|---|---|---|---|---|---|
| 1 | - | Bob Jones | 90.0% | Python, REST APIs, 5+ years experience | None |
| 2 | - | Julia Roberts | 90.0% | Python, REST APIs, 5+ years experience | None |
| 3 | - | Arthur Dent | 80.0% | Python, REST APIs | 5+ years experience |
| 4 | - | Hannah Abbott | 60.0% | Go, REST APIs | Python, 5+ years experience |
| 5 | - | Kevin Bacon | 40.0% | REST APIs | Python, 5+ years experience in Python |

#### Hiring Recommendations
| Verdict | Candidate | Score | Rationale |
|---|---|---|---|
| **Strong Hire** | Bob Jones | 90.0% | The candidate meets all the requirements and has additional relevant experience. |
| **Hire** | Julia Roberts | 90.0% | The candidate meets all the must-have requirements and has relevant experience. |
| **Borderline** | Arthur Dent | 80.0% | The candidate meets some of the must-have requirements, but lacks the required experience. |
| **No Hire** | Hannah Abbott | 60.0% | The candidate lacks the required Python experience and has insufficient years of experience. |
| **No Hire** | Kevin Bacon | 40.0% | The candidate lacks the required Python experience. |

**Advance to interview:** Bob Jones, Julia Roberts

#### Match Details & Reasoning
##### 1. Bob Jones (90.0% Match)
**Recommendation:** Strong Hire

**Reasoning:** The candidate has 7 years of experience with Python, REST APIs, and Kubernetes, meeting all the must-have and nice-to-have requirements.

**Strengths:**
- Python
- REST APIs
- 5+ years experience
- Kubernetes

##### 2. Julia Roberts (90.0% Match)
**Recommendation:** Hire

**Reasoning:** The candidate has 5 years of experience with Python and REST APIs, meeting all the must-have requirements.

**Strengths:**
- Python
- REST APIs
- 5+ years experience

##### 3. Arthur Dent (80.0% Match)
**Recommendation:** Borderline

**Reasoning:** The candidate has 4 years of experience with Python and REST APIs, but falls short of the required 5+ years of experience.

**Strengths:**
- Python
- REST APIs
**Gaps:**
- 5+ years experience
**Suggested Actions:**
- Gain more experience in the field to meet the 5+ years requirement

##### 4. Hannah Abbott (60.0% Match)
**Recommendation:** No Hire

**Reasoning:** The candidate has experience with Go and REST APIs, but lacks Python experience and has only 3 years of experience.

**Strengths:**
- Go
- REST APIs
**Gaps:**
- Python
- 5+ years experience
**Suggested Actions:**
- Learn Python and gain more experience in the field

##### 5. Kevin Bacon (40.0% Match)
**Recommendation:** No Hire

**Reasoning:** The candidate has experience with REST APIs, but lacks Python experience and has most of his experience in Ruby.

**Strengths:**
- REST APIs
**Gaps:**
- Python
- 5+ years experience in Python
**Suggested Actions:**
- Learn Python and gain experience in the field

---

## Flow 2: Requirements Refinement & Re-ranking Explanations

### Input

```text
Must have experience with Go and Kubernetes. Python is nice to have.
```

### Output

### Job Profile Matching Report

#### Extracted Job Requirements
- **Must Have:** Go, Kubernetes
- **Nice To Have:** Python

#### Recruiter Refinement Applied
> Must have experience with Go and Kubernetes. Python is nice to have.

#### Top Candidates Ranking
| Rank | Change | Name | Score | Core Strengths | Key Gaps |
|---|---|---|---|---|---|
| 1 | - | Victor Stone | 100.0% | Go, Kubernetes | None |
| 2 | ▼ -1 | Bob Jones | 80.0% | Kubernetes | Go |
| 3 | ▲ +1 | Hannah Abbott | 60.0% | Go | Kubernetes |
| 4 | ▼ -2 | Julia Roberts | 20.0% | Python | Go, Kubernetes |
| 5 | ▼ -2 | Arthur Dent | 20.0% | Python | Go, Kubernetes |

#### Rank Shift Explanations
- **Bob Jones:** Bob Jones' rank dropped due to his limited direct experience with Go, despite having experience with Kubernetes and Python, which are also required.
- **Hannah Abbott:** Hannah Abbott's rank improved because she has direct experience with Go and can likely learn Kubernetes quickly, making her a strong candidate.
- **Julia Roberts:** Julia Roberts' rank dropped since she lacks experience with Go and Kubernetes, having focused more on full-stack development with Python and React.
- **Arthur Dent:** Arthur Dent's rank dropped as he has no experience with Go or Kubernetes, and his skills are more focused on Python web development.


#### Hiring Recommendations
| Verdict | Candidate | Score | Rationale |
|---|---|---|---|
| **Strong Hire** | Victor Stone | 100.0% | The candidate meets all must-have requirements, having experience with Go and Kubernetes. |
| **Borderline** | Bob Jones | 80.0% | The candidate meets one must-have requirement, having experience with Kubernetes, but lacks experience with Go. |
| **No Hire** | Hannah Abbott | 60.0% | The candidate meets one must-have requirement, having experience with Go, but lacks experience with Kubernetes. |
| **No Hire** | Julia Roberts | 20.0% | The candidate lacks experience with both must-have requirements, Go and Kubernetes. |
| **No Hire** | Arthur Dent | 20.0% | The candidate lacks experience with both must-have requirements, Go and Kubernetes. |

**Advance to interview:** Victor Stone

#### Match Details & Reasoning
##### 1. Victor Stone (100.0% Match)
**Recommendation:** Strong Hire

**Reasoning:** The candidate has 5 years of experience writing microservices in Go and orchestrating container systems with Kubernetes.

**Strengths:**
- Go
- Kubernetes

##### 2. Bob Jones (80.0% Match)
**Recommendation:** Borderline

**Reasoning:** The candidate has experience with Kubernetes but lacks experience with Go.

**Strengths:**
- Kubernetes
**Gaps:**
- Go
**Suggested Actions:**
- Acquire experience with Go

##### 3. Hannah Abbott (60.0% Match)
**Recommendation:** No Hire

**Reasoning:** The candidate has experience with Go but lacks experience with Kubernetes.

**Strengths:**
- Go
**Gaps:**
- Kubernetes
**Suggested Actions:**
- Acquire experience with Kubernetes

##### 4. Julia Roberts (20.0% Match)
**Recommendation:** No Hire

**Reasoning:** The candidate lacks experience with Go and Kubernetes but has experience with Python.

**Strengths:**
- Python
**Gaps:**
- Go
- Kubernetes
**Suggested Actions:**
- Acquire experience with Go and Kubernetes

##### 5. Arthur Dent (20.0% Match)
**Recommendation:** No Hire

**Reasoning:** The candidate lacks experience with Go and Kubernetes but has experience with Python.

**Strengths:**
- Python
**Gaps:**
- Go
- Kubernetes
**Suggested Actions:**
- Acquire experience with Go and Kubernetes

---

## Flow 3: Side-by-Side Candidate Comparison

### Input

```text
Compare Victor Stone and Bob Jones side by side.
```

### Output

##### Candidate Comparison Table
| **Category** | **Victor Stone** | **Bob Jones** |
| --- | --- | --- |
| **Years of Experience** | 5 years | 7 years |
| **Primary Role** | Cloud Backend Developer | DevOps Engineer |
| **Key Skills** | Go, Kubernetes, Docker, GCP, Microservices, Protocol Buffers, Git | Kubernetes, Docker, AWS, Terraform, Linux, Bash, Python, CI/CD, Git |
| **Education** | B.S. in Computer Engineering, Michigan State, 2021 | M.S. in Software Engineering, Boston University, 2019 |
| **Strengths** | Expertise in Go, microservices development, and GCP management | Strong background in DevOps, AWS, Kubernetes, and CI/CD pipeline management |
| **Key Gaps** | Limited experience with AWS and CI/CD pipelines | Less experience with Go and GCP |

##### Summary of Recommendations
Based on the comparison, **Bob Jones** stands out as the stronger candidate due to his broader range of skills, particularly in DevOps, AWS, and CI/CD pipeline management. His 7 years of experience and master's degree in Software Engineering also demonstrate a higher level of maturity and expertise. While Victor Stone has a strong background in Go and GCP, Bob Jones's versatility and experience with multiple cloud platforms (AWS) and technologies (Kubernetes, Terraform) make him a more well-rounded candidate for a leadership role in cloud engineering or DevOps.

---

## Flow 4: Targeted Screening Question Generation

### Input

```text
Get interview questions for Victor Stone.
```

### Output

Here are 3 to 5 customized screening questions for the candidate, along with the rationale behind each question:

1. **Can you explain why your resume highlights experience with Go, while the job description requires 5+ years of experience with Python? How do you think your skills will translate to a Python-based role?**
Rationale: This question probes the gap in programming language experience between the candidate's resume and the job description, and assesses their ability to adapt to a new language.

2. **You've been working at Tech Dynamics since 2021, which is relatively recent. Can you walk me through your decision to join the company, and what you hope to achieve in your next role that you're not currently accomplishing?**
Rationale: This question clarifies the candidate's short-tenure experience and transition, and helps understand their career motivations and expectations.

3. **Although you mention experience with Kubernetes, the job description only considers it a nice-to-have skill. Can you provide specific examples of how you've used Kubernetes in your previous role, and how you think it could be applied to a senior backend engineer position?**
Rationale: This question verifies the depth of the candidate's claims on a secondary skill, and evaluates their ability to think critically about how to apply their knowledge in a new context.

4. **Your resume mentions developing and scaling microservices in Go, but doesn't provide details on your experience with REST APIs. Can you describe a project where you worked with REST APIs, and how you designed and implemented them?**
Rationale: This question probes another gap in the candidate's experience, as the job description requires experience with REST APIs, and assesses their ability to design and implement APIs.

5. **As a cloud systems engineer, can you describe your experience with cloud resource management, and how you've optimized cloud costs and performance in your previous role? How do you think this experience will help you in a senior backend engineer position?**
Rationale: This question verifies the candidate's experience with cloud resource management, which is relevant to the job description, and evaluates their ability to think about the broader implications of their work on cloud costs and performance.

---

## Flow 5: Conversational Q&A Over the Shortlist

### Input

```text
Why did Victor Stone rank higher than Bob Jones?
```

### Output

##### Comparison of Victor Stone and Bob Jones
Victor Stone ranked higher than Bob Jones due to his perfect score of **100.0%** compared to Bob Jones' score of **80.0%**. The key difference is that Victor Stone has **no gaps** in the must-haves, having experience with both **Go** and **Kubernetes**, whereas Bob Jones has a **gap** in **Go**.

---
