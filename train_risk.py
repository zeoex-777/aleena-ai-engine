Structure ippo nallathaanu. 7 review items-um kodil vannittund, gate separation, band-only mode, no anonymous sign-in, call button ellaam sheri. Pakshe **ippo thanne GitHub-il push cheyyaruthu**. Njan code vaayichu, run cheythittilla. Ee kaaryangal koodi cheyyanam:

## 🔴 Push cheyyunnathinu munpe

**1. `compute_ranges`-il NaN bug (OOD silent aayi off aakum)**
Kidney dataset-il missing values und. `np.percentile` NaN-um koode kittiyaal `nan` return cheyyum. Appol `val < nan` ellaam `False` aanu, OOD check onnum trigger aakilla. Fix:
```python
def compute_ranges(X_df):
    out = {}
    for col in X_df.columns:
        s = X_df[col].dropna().astype(float)
        out[col] = [round(float(np.percentile(s, 1)), 3), round(float(np.percentile(s, 99)), 3)]
    return out
```
Retrain cheythittu `print(ranges)` nokkuka. Onnilum `nan` undaakaruthu.

**2. `cp` coding (munpe chodicha cp groupby check ithuvare cheythittilla)**
Cleveland data-il chest pain ullavarekkal **asymptomatic (vedana illathavar)**-ilaanu disease rate koodutal. App-il "0 = No chest pain, 3 = Typical exertional" ennu aanu. Ninte training CSV-yile coding ithumaayi match aanennu ura cheyyuka:
```python
print(df.groupby("cp")["target"].agg(["mean", "count"]))
```
Mapping thettaanenkil model risk **thirichu** kaanikkum. Ithu viva-yil pidikkappedum. Athinu shesham maathram test_4/test_5 expected values ura cheyyuka. Ippo ithu nee ormayil ninnu ezhuthiya guess aanu.

**3. Triage red-flag: emergency miss aakum (safety issue)**
- Negation window clause thaandi pokum. "I have **no** fever but chest pain" → "no " 14 characters-inullil und, so chest pain "negated" aayi emergency **miss**. Clause-aware aakkuka:
```python
CLAUSE_SPLIT = re.compile(r"[,.;]|\b(?:but|and|however|pakshe)\b")
NEG_WORDS = {"no", "not", "without", "never", "don't", "dont"}
NEG_AFTER = {"illa", "ഇല്ല", "അല്ല"}

def is_keyword_mentioned(text, kw):
    for clause in CLAUSE_SPLIT.split(text):
        i = clause.find(kw)
        if i == -1:
            continue
        before = clause[:i].split()[-3:]
        after = clause[i + len(kw):].split()[:2]
        if not (any(w in NEG_WORDS for w in before) or any(w in NEG_AFTER for w in after)):
            return True
    return False
```
- Keywords valare broad aanu. `"തളർച്ച"` ennal sadharana **kshinam** (tiredness) aanu, athu stroke aayi Emergency aakum. `"fits"` "benefits" ilum match aakum. `"രക്തസ്രാവം"` ethu bleeding-inum match aakum. Maattuka: `"one side weak"`, `"ഒരു വശം തളർ"`, `r"\bfits\b"` (word boundary), `"heavy bleeding"`, `"അമിത രക്തസ്രാവം"`.
- Loop `break` first match-il nilkkum. "chest pain + marikkaan thonnunnu" aayaal mental-health advice (Tele-MANAS) varilla. Mental-health rules aadyam check cheyyuka, allenkil ellaa matches-um collect cheyyuka.

## 🟡 Cheyyanam

**4. API key `strings.xml`-il vechittum APK-yil thanne und.** Ithu Java-yil hardcode cheyyaathathu mathram aanu, decompile cheythaal key kittum. GitHub-il pokaathirikkan `local.properties` → `buildConfigField` upayogikkuka, `local.properties` `.gitignore`-il. Pazhaya key repo history-il und, athu rotate cheythu enn urappikkuka. Report-il "deterrent mathram, Firebase ID-token verification future work" ennu ezhuthuka.

**5. Booking/Firebase**
- `patAppt`-il `slotKey` illa. Patient cancel cheyyumbol `BookedSlots` free aakkan key venam. `patAppt.put("slotKey", slotKey)` add cheyyuka. Cancel-um oru multi-path `updateChildren` aakkuka (BookedSlots null + 2 status Cancelled).
- Puthiya fields (`calibratedScore`, `language`, `symptoms`, `doctorAiSuggestion`) ninte publish cheytha rules-il allowed aano? Rules-il `$other: {".validate": false}` pole ethenkilum undenkil write **silent aayi reject** aakum, kaaranam `saveScreeningToFirebase`-il `.setValue(record)`-inu failure listener illa. Listener add cheyyuka. Rules Simulator-il ee 2 write test cheyyuka.
- `slotKey` format: `dd-MM-yyyy_hh-mm_AM`. Hour-um 2-digit aanennu ura cheyyuka (`09-30`, `9-30` alla).

**6. Deploy order:** Render Environment-il `ALEENA_API_KEY` set cheyyuka (app-ile key thanne). Appol mathram `pip install … && python train_risk.py && pytest -q` build pass aakum. Pytest fail aayaal log ayakkuka.

**7. Chinna kaaryangal:** FastAPI 422 error-inte `detail` oru list aanu, Toast-il ugly aayi varum, generic message kaanikkuka. `exang=1` aayaal score pinneyum suppress aakum, viva demo-kku `exang=0` profile edukkuka.

## Order
`compute_ranges` fix + `cp` groupby check → retrain → `ranges` print nokkuka → triage fix → Render env set → push → rules simulator test.

Ithokke kazhinjaal `train_risk.py`-ile groupby output-um pytest result-um ayakku. Appol njan test expectations exact aayi correct cheythu tharaam.
