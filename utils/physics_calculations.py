"""
physics_calculations.py

Utility module for pump physics calculations.
Includes functions for Head, Efficiency, Power, and NPSH.
"""

import numpy as np

GRAVITY = 9.81  # m/s^2

def calculate_head(p_suc_bar, p_dis_bar, sg=0.85):
    """
    Calculate Total Dynamic Head (TDH) in meters.
    
    Args:
        p_suc_bar (float): Suction pressure in bar (gauge)
        p_dis_bar (float): Discharge pressure in bar (gauge)
        sg (float): Specific Gravity of fluid (default 0.85 for Amine)
        
    Returns:
        float: Head in meters
    """
    # 1 bar = 100 kPa
    # Head (m) = (P_dis - P_suc) * 100000 / (rho * g)
    # rho = sg * 1000
    # Head = (Pd - Ps) * 100 / (sg * 9.81) ? No, simpler:
    # Head = (Pd - Ps) * 10.2 / SG (approximation where 1 bar ~ 10.2 m H2O)
    
    diff_bar = p_dis_bar - p_suc_bar
    head = diff_bar * 10.197 / sg
    return head

def calculate_hydraulic_power(flow_m3h, head_m, sg=0.85):
    """
    Calculate Hydraulic Power (Ph) in kW.
    
    Args:
        flow_m3h (float): Flow rate in m3/h
        head_m (float): Head in meters
        sg (float): Specific Gravity
        
    Returns:
        float: Hydraulic Power in kW
    """
    # Ph (kW) = (Q * H * SG) / 367
    return (flow_m3h * head_m * sg) / 367.0

def calculate_efficiency(flow_m3h, head_m, voltage_v=380, current_a=0, pf=0.85, motor_eff=0.92, sg=0.85):
    """
    Calculate Pump Efficiency.
    
    Args:
        flow_m3h (float): Flow rate
        head_m (float): Head
        voltage_v (float): Voltage (Line-to-Line)
        current_a (float): Current
        pf (float): Power Factor
        motor_eff (float): Motor Efficiency
        sg (float): Specific Gravity
        
    Returns:
        float: Pump Efficiency (0.0 - 1.0)
    """
    if current_a <= 0 or voltage_v <= 0:
        return 0.0
        
    ph = calculate_hydraulic_power(flow_m3h, head_m, sg)
    
    # Electric Power (Pe) = sqrt(3) * V * I * PF / 1000 (kW)
    pe = (1.732 * voltage_v * current_a * pf) / 1000.0
    
    # Shaft Power (P_shaft) = Pe * Motor_Eff
    p_shaft = pe * motor_eff
    
    if p_shaft <= 0: return 0.0
    
    eff = ph / p_shaft
    return eff

def calculate_npsha(p_suc_bar, p_vapor_bar, temp_c, sg=0.85, atm_bar=1.013):
    """
    Calculate NPSH Available (NPSHa).
    
    Args:
        p_suc_bar (float): Suction Pressure Gauge
        p_vapor_bar (float): Vapor Pressure at Temperature
        temp_c (float): Temperature
        sg (float): Specific Gravity
        atm_bar (float): Atmospheric Pressure
        
    Returns:
        float: NPSHa in meters
    """
    # NPSHa = (P_suc_abs - P_vapor) / (rho * g) + V^2/2g
    # P_suc_abs = P_suc_gauge + P_atm
    
    p_abs = p_suc_bar + atm_bar
    head_abs = (p_abs - p_vapor_bar) * 10.197 / sg
    
    # Velocity head is usually small but can be added if pipe diameter is known
    # Assuming negligible for this high-level calc or included in P_suc (total head)
    
    return max(0, head_abs)

def affinity_laws(q1, n1, n2):
    """
    Calculate new flow based on speed change (Affinity Laws).
    Q2 = Q1 * (N2 / N1)
    """
    if n1 == 0: return 0
    return q1 * (n2 / n1)
