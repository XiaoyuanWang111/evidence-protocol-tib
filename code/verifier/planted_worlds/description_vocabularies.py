"""The four domain vocabularies that descriptions.py draws the names, descriptions and notes of the grouping columns
from (data only).

One vocabulary per world template of the generator, chosen from the world's id prefix (Agro: agri, Education:
education, Energy: energy, Health: clinical). Each is written for the template's measured variables: agri for
smallholder maize fields (grain yield change, grain protein change), education for secondary-school students (test
score change, wellbeing score change), energy for lithium-ion cells in an ageing study (capacity fade, resistance
growth), clinical for a clinical cohort (systolic blood pressure change, arterial stiffness change).

Per domain:
    unit         what one row of the table is
    intro        paraphrases of the study paragraph (never a column, a number of levels or a measured variable)
    processing   options for slot A (6 levels, a processing unit): name, desc paraphrases, note paraphrases (the note
                 of the condition note: in domain words, that measurement conditions changed between the levels)
                 and the nested sub-unit of slot N (4 per level of A: name, desc paraphrases; "{A}" is A's name)
    technical    other units of the measurement, handling or recording process: name, (fewest, most) plausible levels,
                 desc paraphrases, note paraphrases (the note of the condition wrong_note when the column is its
                 target)
    substantive  properties of the units studied or of their origin: name, (fewest, most) levels, desc paraphrases
Column names are written in backticks in every text. No text uses a word of descriptions.FORBIDDEN or an internal
column name of the rule's table (seven_groupings.GROUP_COLUMNS); no name equals one, and no name equals a measured
variable of the template.
"""

from __future__ import annotations


def _t(name, lo, hi, desc, note):
    return {"name": name, "levels": (lo, hi), "desc": list(desc), "note": list(note)}


def _s(name, lo, hi, desc):
    return {"name": name, "levels": (lo, hi), "desc": list(desc)}


DOMAINS = {
    # ------------------------------------------------------------------------------------------------ agri
    "agri": {
        "label": "field study of smallholder maize farms",
        "unit": "field",
        "intro": [
            ("A field study followed smallholder maize farms through one growing season. On each farm one field was "
             "monitored, the change in grain yield and in grain protein against the previous season was measured, "
             "and grain samples were analysed in a central laboratory."),
            ("This study of smallholder maize fields recorded field and management characteristics and measured how "
             "grain yield and grain protein changed from one season to the next. Grain samples from the fields were "
             "processed and analysed centrally."),
            ("Maize fields on participating smallholder farms were monitored for a season to study what is associated "
             "with the change in grain yield. Field staff harvested a sample area of every field and took grain "
             "samples, which a central laboratory weighed and analysed for protein."),
        ],
        "processing": [
            {"name": "lab_run",
             "desc": ["the laboratory run in which the field's grain samples were analysed",
                      "the analysis run at the central laboratory that measured the field's samples"],
             "note": [("Between lab runs the extraction solution was remade and the analyser was recalibrated, so the "
                       "measurement conditions changed from one `lab_run` to the next."),
                      ("Each `lab_run` used a new reference sample and a freshly prepared extraction solution, so the "
                       "conditions of measurement were not the same from one `lab_run` to another.")],
             "nested": {"name": "drying_tray",
                        "desc": ["the drying tray within the `{A}` that held the sample; each run used four trays",
                                 "the tray on which the sample was dried (four per `{A}`)"]}},
            {"name": "harvest_campaign",
             "desc": ["the yield measurement campaign in which the field was harvested and sampled",
                      "the campaign of harvest measurements during which the field's sample area was cut"],
             "note": [("Each `harvest_campaign` used a different set of moisture meters and a revised threshing "
                       "protocol, so the measurement conditions changed between campaigns."),
                      ("The moisture correction and the grain cleaning procedure were changed between campaigns, so "
                       "the conditions of measurement differed from one `harvest_campaign` to the next.")],
             "nested": {"name": "sampling_day",
                        "desc": ["the day within the `{A}` on which the field was sampled; each campaign lasted "
                                 "four days",
                                 "the sampling day (four per `{A}`)"]}},
        ],
        "technical": [
            _t("field_technician", 3, 10,
               ["the field staff member who harvested the sample area", "the person who sampled the field"],
               ["Each `field_technician` cut the sample area at their own height and bagged the grain in their own "
                "way, so the sampling procedure differed between them.",
                "The field staff were trained separately and did not use the same sampling frame, so how a field "
                "was measured depended on the `field_technician`."]),
            _t("scale_unit", 3, 5,
               ["the weighing scale used for the field's grain", "the balance on which the grain was weighed"],
               ["The scales were calibrated on different dates, and one `scale_unit` drifted during the season, so "
                "weighing conditions differed between them.",
                "Each `scale_unit` had its own calibration weight, and they were never checked against each other."]),
            _t("recorder", 3, 10,
               ["the person who wrote the field measurements on the data sheet", "the data recorder"],
               ["Each `recorder` used their own conventions for rounding and for missing values.",
                "The recorders worked from different versions of the data sheet, so values were recorded "
                "differently depending on the `recorder`."]),
            _t("drying_oven", 3, 5,
               ["the oven in which the grain samples were dried", "the drying oven used for the samples"],
               ["The ovens ran at different temperatures, and one `drying_oven` had a faulty fan, so drying "
                "conditions differed between them.",
                "Each `drying_oven` had its own thermostat setting, and the ovens were never compared."]),
            _t("bag_rack", 10, 24,
               ["the rack where the sample bags were kept before drying", "the storage rack for the sample bags"],
               ["Bags on some racks waited much longer before drying than bags on others, so storage conditions "
                "depended on the `bag_rack`.",
                "The racks stood in different parts of the store, some next to a heater, so storage depended on the "
                "`bag_rack`."]),
            _t("harvest_team", 5, 20,
               ["the team that harvested the field's sample area", "the harvesting team"],
               ["Each `harvest_team` threshed the grain with its own machine and cleaned it in its own way.",
                "The teams used threshers of different ages, and their grain losses were never checked, so the "
                "measurement depended on the `harvest_team`."]),
            _t("data_tablet", 5, 20,
               ["the tablet on which the field measurements were entered", "the data entry tablet"],
               ["The tablets ran different versions of the entry app, which recorded values differently from one "
                "`data_tablet` to another.",
                "Each `data_tablet` had its own unit settings, and some converted the weights before storing them."]),
        ],
        "substantive": [
            _s("cultivar", 3, 10, ["the maize variety sown on the field", "the cultivar grown on the field"]),
            _s("soil_type", 3, 5, ["the soil type of the field", "the field's soil class"]),
            _s("agro_zone", 3, 5, ["the agro-ecological zone the farm lies in", "the farm's agro-ecological zone"]),
            _s("irrigation_scheme", 3, 5, ["the irrigation scheme that supplies the farm",
                                           "the scheme the farm draws its water from"]),
            _s("district", 3, 20, ["the district where the farm is located",
                                   "the administrative district of the farm"]),
            _s("cooperative", 5, 20, ["the farmers' cooperative the farm belongs to", "the farm's cooperative"]),
            _s("village", 10, 20, ["the village the farm belongs to", "the farm's village"]),
        ],
    },
    # ------------------------------------------------------------------------------------------------ education
    "education": {
        "label": "study of secondary-school students",
        "unit": "student",
        "intro": [
            ("A study of secondary-school students measured the change in achievement test scores and in a "
             "wellbeing score over one school year. Students sat a written test and filled in a wellbeing "
             "questionnaire at the start and at the end of the year, and the papers were scored centrally."),
            ("This study followed secondary-school students for a school year and recorded student and school "
             "characteristics. Achievement was measured with a written test and wellbeing with a questionnaire, both "
             "scored by a central team."),
            ("Students in participating secondary schools took a written achievement test and a wellbeing "
             "questionnaire twice, a year apart, to study what is associated with the change in their scores."),
        ],
        "processing": [
            {"name": "assessment_wave",
             "desc": ["the wave of testing in which the student sat the end-of-year test",
                      "the assessment wave of the student's end-of-year test"],
             "note": [("The answer sheets were redesigned and the time allowed was changed between assessment waves, "
                       "so the testing conditions were not the same from one `assessment_wave` to the next."),
                      ("Each `assessment_wave` took place under a revised testing protocol with a different answer "
                       "sheet, so the conditions of testing changed between waves.")],
             "nested": {"name": "test_room",
                        "desc": ["the room within the `{A}` where the student sat the test; each wave used four "
                                 "rooms",
                                 "the testing room (four per `{A}`)"]}},
            {"name": "scoring_round",
             "desc": ["the round in which the student's papers were scored", "the scoring round of the papers"],
             "note": [("Each `scoring_round` worked from a revised scoring guide, so the conditions under which the "
                       "papers were scored changed from one round to the next."),
                      ("Between scoring rounds the rubric was changed and the anchor papers were replaced, so scoring "
                       "differed from one `scoring_round` to the next.")],
             "nested": {"name": "scoring_table",
                        "desc": ["the table of scorers within the `{A}`; each round had four tables",
                                 "the scorer table (four per `{A}`)"]}},
        ],
        "technical": [
            _t("test_administrator", 3, 10,
               ["the person who administered the test", "the test administrator"],
               ["Each `test_administrator` gave the instructions in their own words and kept time differently.",
                "The administrators were trained separately and did not read the same script, so testing "
                "conditions depended on the `test_administrator`."]),
            _t("scorer", 5, 20,
               ["the person who scored the paper", "the scorer of the paper"],
               ["Scorers were not calibrated against each other, and each `scorer` applied the rubric in their own "
                "way.",
                "Each `scorer` had their own reading of the borderline cases in the rubric, so scoring depended on "
                "the `scorer`."]),
            _t("entry_operator", 3, 5,
               ["the clerk who entered the scores into the database", "the person who keyed in the scores"],
               ["Each `entry_operator` used their own conventions for blank answers.",
                "The clerks keyed the scores from different versions of the score sheet, depending on the "
                "`entry_operator`."]),
            _t("test_form", 3, 5,
               ["the version of the test booklet the student received", "the test form"],
               ["The test forms were never equated, and their items differed in difficulty from one `test_form` to "
                "another.",
                "Each `test_form` was assembled by a different author with their own item selection, so the "
                "measurement differed between forms."]),
            _t("proctor", 5, 20,
               ["the person who supervised the room during the test", "the proctor on duty"],
               ["Each `proctor` enforced the time limit in their own way.",
                "The proctors allowed different amounts of extra time, so testing conditions depended on the "
                "`proctor`."]),
            _t("scanning_station", 3, 10,
               ["the scanner station that digitised the student's papers", "the station where the papers were scanned"],
               ["The scanners were set to different resolutions, and one `scanning_station` misread faint marks, so "
                "the capture of answers differed between stations.",
                "Each `scanning_station` ran its own version of the mark-reading software."]),
        ],
        "substantive": [
            _s("school_type", 3, 4, ["the type of school the student attends", "the school type"]),
            _s("grade_level", 3, 5, ["the student's grade", "the school year the student is in"]),
            _s("home_language", 3, 5, ["the language spoken at the student's home", "the home language"]),
            _s("study_track", 3, 3, ["the student's study track", "the track the student follows"]),
            _s("parental_education", 3, 5, ["the highest education of the student's parents",
                                            "the parents' highest level of education"]),
            _s("school_district", 5, 10, ["the district of the student's school", "the school district"]),
            _s("school", 10, 20, ["the school the student attends", "the student's school"]),
            _s("neighbourhood", 10, 20, ["the neighbourhood where the student lives",
                                         "the student's home neighbourhood"]),
        ],
    },
    # ------------------------------------------------------------------------------------------------ clinical
    "clinical": {
        "label": "clinical cohort study",
        "unit": "participant",
        "intro": [
            ("A clinical cohort study followed adults recruited through outpatient clinics. Systolic blood pressure "
             "and arterial stiffness were measured at enrolment and again at a follow-up examination a year later, "
             "and a blood sample taken at enrolment was analysed in a central laboratory."),
            ("This cohort study recorded participant characteristics and measured the change in systolic blood "
             "pressure and in arterial stiffness between two clinic examinations. Blood samples were analysed in a "
             "single central laboratory."),
            ("Adults enrolled at outpatient clinics were examined twice, a year apart, to study factors associated "
             "with the change in their blood pressure and arterial stiffness; blood markers were measured centrally "
             "from samples taken at enrolment."),
        ],
        "processing": [
            {"name": "exam_round",
             "desc": ["the round of follow-up examinations in which the participant's blood pressure and arterial "
                      "stiffness were measured",
                      "the examination round of the participant's follow-up visit"],
             "note": [("The measurement protocol was revised between examination rounds (the cuff size rule and the "
                       "number of readings averaged), so the measurement conditions changed from one `exam_round` to "
                       "the next."),
                      ("Each `exam_round` used recalibrated devices and a revised measurement protocol, so the "
                       "conditions of measurement were not the same from one `exam_round` to another.")],
             "nested": {"name": "exam_day",
                        "desc": ["the clinic day within the `{A}` on which the participant was examined; each round "
                                 "lasted four days",
                                 "the examination day (four per `{A}`)"]}},
            {"name": "measurement_session",
             "desc": ["the clinic session in which the participant's follow-up measurements were taken",
                      "the measurement session of the follow-up visit"],
             "note": [("Each `measurement_session` used devices freshly calibrated under a different service "
                       "contract, so measurement conditions differed from one session to the next."),
                      ("Between measurement sessions the stiffness device was re-zeroed against a different reference, "
                       "so the conditions of measurement changed from one `measurement_session` to the next.")],
             "nested": {"name": "session_block",
                        "desc": ["the time block within the `{A}` in which the participant was measured; each "
                                 "session had four blocks",
                                 "the block of appointments (four per `{A}`)"]}},
        ],
        "technical": [
            _t("research_nurse", 3, 10,
               ["the research nurse who took the follow-up measurements", "the nurse who measured the participant"],
               ["Each `research_nurse` used their own resting time and arm position, which were never standardised.",
                "The nurses were trained at different times and placed the cuff differently, so the measurement "
                "depended on the `research_nurse`."]),
            _t("bp_monitor", 3, 5,
               ["the blood pressure monitor used at the follow-up visit", "the monitor (one of several) used"],
               ["The monitors were calibrated separately, and one `bp_monitor` read high after a repair, so readings "
                "depended on the device.",
                "Each `bp_monitor` had its own calibration schedule, and they were never checked against each "
                "other."]),
            _t("entry_clerk", 3, 10,
               ["the staff member who typed the results into the study database", "the person who entered the results"],
               ["Data entry was not double-checked, and each `entry_clerk` used their own rounding conventions.",
                "The clerks worked with different versions of the entry form, which changed how values were "
                "recorded from one `entry_clerk` to another."]),
            _t("analyser", 3, 5,
               ["the laboratory analyser on which the blood sample was measured",
                "the instrument (one of several of the same model) that measured the blood sample"],
               ["The analysers were calibrated separately, and their detectors were of different ages, so readings "
                "depended on the `analyser`.",
                "Each `analyser` had its own calibration schedule, and one of them was moved to another room during "
                "the study."]),
            _t("exam_room", 3, 10,
               ["the room in which the follow-up examination took place", "the examination room"],
               ["The rooms differed in temperature and noise, and the couch in one `exam_room` was replaced during "
                "the study, so measurement conditions depended on the room.",
                "Each `exam_room` had its own wall-mounted device and its own routine for the resting period."]),
            _t("freezer_box", 10, 24,
               ["the storage box in which the blood sample was kept", "the numbered box that held the sample aliquot"],
               ["The boxes were filled at different times, so samples spent different lengths of time in storage "
                "depending on their `freezer_box`.",
                "Boxes were thawed and refrozen a different number of times, so the handling of a sample depended "
                "on its `freezer_box`."]),
            _t("phlebotomist", 5, 20,
               ["the nurse who drew the blood sample", "the staff member who took the blood sample"],
               ["Each `phlebotomist` used their own tourniquet time and tube order, which were never standardised.",
                "The staff differed in how long the samples stood before centrifugation, depending on the "
                "`phlebotomist`."]),
        ],
        "substantive": [
            _s("region", 3, 10, ["the region where the participant lives", "the participant's region of residence"]),
            _s("household_type", 3, 5, ["the type of household the participant lives in",
                                        "the participant's household type"]),
            _s("referral_route", 3, 5, ["the route by which the participant was referred to the clinic",
                                        "how the participant came to be referred"]),
            _s("occupation_group", 3, 10, ["the participant's occupational group",
                                           "the kind of work the participant does"]),
            _s("insurance_type", 3, 4, ["the participant's type of health insurance", "the insurance type"]),
            _s("clinic", 5, 20, ["the outpatient clinic where the participant was recruited",
                                 "the recruiting clinic"]),
            _s("home_district", 10, 20, ["the district where the participant lives",
                                         "the participant's home district"]),
        ],
    },
    # ------------------------------------------------------------------------------------------------ energy
    "energy": {
        "label": "ageing study of lithium-ion cells",
        "unit": "cell",
        "intro": [
            ("A reliability study of lithium-ion cells measured capacity fade and the growth of internal resistance "
             "after a fixed ageing programme. Each cell was characterised before and after ageing in the test "
             "laboratory."),
            ("This study aged lithium-ion cells under controlled cycling and recorded cell design and usage "
             "characteristics. Capacity and internal resistance were measured before and after ageing to give the "
             "fade and the resistance growth of each cell."),
            ("Lithium-ion cells were aged in a test laboratory to study what is associated with capacity fade and "
             "resistance growth; every cell was measured at the start and at the end of its ageing programme."),
        ],
        "processing": [
            {"name": "test_campaign",
             "desc": ["the ageing test campaign in which the cell was cycled and measured",
                      "the campaign of the test laboratory in which the cell was aged"],
             "note": [("Between test campaigns the laboratory recalibrated its current sources and changed the ageing "
                       "temperature set-up, so the measurement conditions changed from one `test_campaign` to the "
                       "next."),
                      ("Each `test_campaign` ran with a new version of the test software and a different temperature "
                       "calibration, so the conditions of measurement differed between campaigns.")],
             "nested": {"name": "test_rack",
                        "desc": ["the rack within the `{A}` that held the cell during cycling; each campaign used "
                                 "four racks",
                                 "the cycling rack (four per `{A}`)"]}},
            {"name": "characterisation_run",
             "desc": ["the characterisation run in which the cell's final capacity and resistance were measured",
                      "the measurement run of the end-of-test capacity and resistance checks"],
             "note": [("The current shunts were recalibrated and the rest time before the reading was changed between "
                       "characterisation runs, so conditions differed from one `characterisation_run` to the next."),
                      ("Each `characterisation_run` used a different current calibration and a revised temperature "
                       "soak, so the conditions of measurement changed between runs.")],
             "nested": {"name": "channel_group",
                        "desc": ["the group of test channels within the `{A}` that measured the cell; each run used "
                                 "four groups",
                                 "the channel group (four per `{A}`)"]}},
        ],
        "technical": [
            _t("cycler", 3, 10,
               ["the battery cycler on which the cell was aged", "the cycling instrument used for the cell"],
               ["The cyclers came from two manufacturers and were calibrated on different dates, so the current "
                "applied depended on the `cycler`.",
                "Each `cycler` had its own current calibration, and one was repaired during the study."]),
            _t("thermal_chamber", 3, 5,
               ["the thermal chamber that held the cell during ageing", "the temperature chamber used"],
               ["The chambers held their set temperature to different tolerances, so the ageing conditions depended "
                "on the `thermal_chamber`.",
                "Each `thermal_chamber` had its own temperature sensor, and the sensors were never compared."]),
            _t("test_engineer", 3, 10,
               ["the engineer who set up the cell's test", "the test engineer responsible for the cell"],
               ["Each `test_engineer` mounted the cells and set the contact pressure in their own way.",
                "The engineers used their own test templates, so the procedure depended on the `test_engineer`."]),
            _t("impedance_analyser", 3, 5,
               ["the impedance analyser that measured the cell's resistance", "the analyser used for resistance"],
               ["The analysers were calibrated separately, and one `impedance_analyser` drifted during the study.",
                "Each `impedance_analyser` used its own cable set, which changed the readings from one analyser to "
                "another."]),
            _t("cell_fixture", 5, 20,
               ["the fixture that held the cell during measurement", "the cell holder used for the checks"],
               ["The fixtures had contacts of different wear, so the measured resistance depended on the "
                "`cell_fixture`.",
                "Each `cell_fixture` applied a different clamping pressure, which was never checked."]),
            _t("data_logger", 5, 20,
               ["the data logger that recorded the cell's test data", "the logger used for the cell"],
               ["The loggers ran different firmware versions, which recorded values differently from one "
                "`data_logger` to another.",
                "Each `data_logger` had its own sampling interval and clock settings."]),
            _t("transfer_tray", 10, 24,
               ["the tray on which the cell waited between test steps", "the transfer tray of the cell"],
               ["Cells on some trays waited days longer between test steps than cells on others, so the handling "
                "depended on the `transfer_tray`.",
                "The trays stood in different parts of the laboratory, some near a heater, so the rest conditions "
                "depended on the `transfer_tray`."]),
        ],
        "substantive": [
            _s("use_profile", 3, 5, ["the duty profile the cell was aged under", "the usage profile applied to the cell"]),
            _s("cell_model", 3, 10, ["the commercial cell model", "the model of the cell"]),
            _s("electrode_design", 3, 5, ["the electrode design of the cell", "the cell's electrode design"]),
            _s("application", 3, 5, ["the application the cell type is made for", "the cell's intended application"]),
            _s("field_site", 5, 20, ["the site where the cell had been in service before the study",
                                     "the service site the cell came from"]),
            _s("customer_fleet", 10, 20, ["the customer fleet the cell came from", "the fleet the cell was taken from"]),
        ],
    },
}

DATA_SENTENCE = [
    "The table has one row per {unit}. Besides the measured variables it has seven grouping columns:",
    "Each row of the table is one {unit}. Next to the measured variables, the table carries seven grouping columns:",
]
NOTES_HEADING = "Notes on data collection:"
