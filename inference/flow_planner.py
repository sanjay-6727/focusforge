import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

# Constants
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_WEIGHTS = {
    "Monday": 1.1, "Tuesday": 1.05, "Wednesday": 1.0,
    "Thursday": 0.95, "Friday": 0.9, "Saturday": 0.85, "Sunday": 0.8
}

def generate_timetable(predictor, user_state, subjects, college_schedule, preferences):
    """
    Generates a cognitively optimized weekly timetable based on productivity 
    predictions and burnout risk mitigation.
    """
    # 1. Initialization & Config
    timetable = {day: [] for day in WEEKDAYS}
    explanations = []
    daily_load = {day: 0 for day in WEEKDAYS}
    daily_risk_sum = {day: 0.0 for day in WEEKDAYS}
    last_subject = {} # subject_name -> (day, hour)
    last_rest_hour = {day: -10 for day in WEEKDAYS}
    placed_slots = set() # (day, hour)

    flow_cfg = _get_flow_config(preferences.get('flow_mode', 'Balanced'))
    
    wake_h = int(preferences['wake_up'].split(':')[0])
    sleep_h = int(preferences['sleep_time'].split(':')[0])
    max_daily = preferences['max_daily_hours']

    # 2. Candidate Slot Scoring (Pre-compute for efficiency)
    candidate_slots = _get_scored_slots(
        predictor, user_state, wake_h, sleep_h, 
        college_schedule, flow_cfg['burnout_penalty']
    )

    # 3. Subject Prioritization
    subjects_sorted = sorted(
        subjects,
        key=lambda s: s['priority'] * s['difficulty'] * s.get('sessions_per_week', 4),
        reverse=True
    )

    # 4. Allocation Loop
    metrics_acc = {"deep": 0, "light": 0, "rest": 0, "risks": []}

    for subject in subjects_sorted:
        needed = subject.get('sessions_per_week', 4)
        placed = 0

        for slot in candidate_slots:
            day, hr = slot['day'], slot['hour']

            # Constraint Checks
            if daily_load[day] >= max_daily or (day, hr) in placed_slots:
                continue
            if last_subject.get(subject['name']) == (day, hr - 1):
                continue
            if subject['type'] == 'deep' and slot['productivity'] < flow_cfg['min_prod']:
                continue

            # Place Study Session
            session = {
                'start': f"{hr:02d}:00",
                'end': f"{hr + 1:02d}:00",
                'subject': subject['name'],
                'type': subject['type'],
                'productivity': round(slot['productivity']),
                'risk': round(slot['risk_pct'])
            }
            timetable[day].append(session)
            
            # State Updates
            placed_slots.add((day, hr))
            last_subject[subject['name']] = (day, hr)
            daily_load[day] += 1
            daily_risk_sum[day] += slot['risk_pct']
            placed += 1
            
            # Metrics Tracking
            metrics_acc[subject['type']] += 1
            metrics_acc["risks"].append(slot['risk_pct'])

            # 5. Recovery Logic (Deep Work Only)
            if flow_cfg['add_break'] and subject['type'] == 'deep':
                placed_rest = _insert_breaks(
                    timetable, day, hr, sleep_h, 
                    flow_cfg['break_len'], placed_slots, last_rest_hour
                )
                metrics_acc["rest"] += placed_rest

            if placed >= needed:
                break
        
        if placed < needed:
            explanations.append(f"⚠️ {subject['name']}: {placed}/{needed} sessions. Constraints met.")

    # 6. Finalization & Metrics
    for day in WEEKDAYS:
        timetable[day].sort(key=lambda x: x['start'])

    return timetable, explanations, _compile_metrics(metrics_acc, daily_load, daily_risk_sum)

# --- Helper Logic to keep the main function clean ---

def _get_flow_config(mode):
    modes = {
        "Sprint (push hard)":  {'add_break': False, 'break_len': 0, 'burnout_penalty': 1.0, 'min_prod': 60},
        "Recovery (gentle)": {'add_break': True,  'break_len': 2, 'burnout_penalty': 2.5, 'min_prod': 75},
        "Balanced":          {'add_break': True,  'break_len': 1, 'burnout_penalty': 1.5, 'min_prod': 70}
    }
    return modes.get(mode, modes["Balanced"])

def _get_scored_slots(predictor, state, wake, sleep, college, penalty_mod):
    slots = []
    c_days = college['days']
    c_range = range(int(college['start'].split(':')[0]), int(college['end'].split(':')[0]))
    
    for day in WEEKDAYS:
        is_college_day = day in c_days
        for hr in range(wake, sleep):
            if is_college_day and hr in c_range:
                continue
            
            pred = predictor.predict(state, hr)
            risk_pct = pred['burnout_risk'] * 100
            score = (pred['productivity'] - (risk_pct * penalty_mod)) * DAY_WEIGHTS.get(day, 1.0)
            
            slots.append({
                'day': day, 'hour': hr, 'score': score,
                'productivity': pred['productivity'], 'risk_pct': risk_pct
            })
    return sorted(slots, key=lambda x: x['score'], reverse=True)

def _insert_breaks(timetable, day, start_hr, sleep_h, length, placed_slots, last_rest):
    added = 0
    curr = start_hr + 1
    while added < length and curr < sleep_h:
        # Check if the hour is free and not immediate following another rest
        if (day, curr) not in placed_slots and curr > last_rest[day] + 1:
            timetable[day].append({
                'start': f"{curr:02d}:00", 'end': f"{curr+1:02d}:00",
                'subject': "Recovery Break", 'type': 'rest'
            })
            placed_slots.add((day, curr))
            last_rest[day] = curr
            added += 1
        curr += 1
    return added

def _compile_metrics(acc, daily_load, daily_risk_sum):
    return {
        "total_deep_hours": acc["deep"],
        "total_light_hours": acc["light"],
        "total_rest_hours": acc["rest"],
        "avg_burnout_risk": round(np.mean(acc["risks"]), 1) if acc["risks"] else 0,
        "highest_load_day": max(daily_load, key=daily_load.get) if any(daily_load.values()) else None,
        "risk_weighted_day": max(daily_risk_sum, key=daily_risk_sum.get) if any(daily_risk_sum.values()) else None
    }