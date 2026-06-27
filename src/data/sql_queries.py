BUREAU_AGG_QUERY = """
SELECT 
    SK_ID_CURR,
    COUNT(SK_ID_BUREAU) as bureau_count,
    SUM(AMT_CREDIT_SUM) as total_bureau_credit,
    SUM(AMT_CREDIT_SUM_DEBT) as total_bureau_debt
FROM read_csv_auto('data/raw/bureau.csv')
GROUP BY SK_ID_CURR
"""

PREV_APP_AGG_QUERY = """
SELECT
    SK_ID_CURR,
    COUNT(SK_ID_PREV) as prev_app_count,
    AVG(AMT_APPLICATION) as avg_prev_app_amt,
    SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END) as approved_prev_app_count
FROM read_csv_auto('data/raw/previous_application.csv')
GROUP BY SK_ID_CURR
"""

MAIN_JOIN_QUERY = f"""
WITH bureau_agg AS (
    {BUREAU_AGG_QUERY}
),
prev_app_agg AS (
    {PREV_APP_AGG_QUERY}
)
SELECT 
    app.*,
    COALESCE(b.bureau_count, 0) as bureau_count,
    COALESCE(b.total_bureau_credit, 0.0) as total_bureau_credit,
    COALESCE(b.total_bureau_debt, 0.0) as total_bureau_debt,
    COALESCE(p.prev_app_count, 0) as prev_app_count,
    COALESCE(p.avg_prev_app_amt, 0.0) as avg_prev_app_amt,
    COALESCE(p.approved_prev_app_count, 0) as approved_prev_app_count
FROM read_csv_auto('data/raw/application_train.csv') app
LEFT JOIN bureau_agg b ON app.SK_ID_CURR = b.SK_ID_CURR
LEFT JOIN prev_app_agg p ON app.SK_ID_CURR = p.SK_ID_CURR
"""
