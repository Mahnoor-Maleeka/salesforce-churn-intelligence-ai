/**
 * Bulkified REST client calling the external ML Churn & Expansion Intelligence API
 * via Named Credential (callout:Churn_AI_API).
 */
public with sharing class AccountChurnScoringService {
    private static final String NAMED_CREDENTIAL_PREFIX = 'callout:Churn_AI_API';
    private static final Integer TIMEOUT_MS = 15000;

    public class ChurnScoringException extends Exception {}

    public class AccountFeaturesPayload {
        public String account_id;
        public String account_name;
        public String segment;
        public String industry;
        public Decimal arr_usd;
        public Integer contracted_vehicles;
        public Integer tenure_months;
        public Integer days_to_renewal;
        public Integer billing_overdue_days;
        public Integer nps_score;
        public Integer qbr_completed_last_90d;
        public Integer exec_sponsor_engaged;
        public Integer active_vehicles_30d;
        public Decimal avg_daily_logins_30d;
        public Decimal prior_30d_logins;
        public Decimal safety_alerts_per_vehicle;
        public Decimal eld_compliance_rate;
        public Integer api_integration_active;
        public Decimal feature_adoption_score;
        public Integer support_tickets_30d;
        public Integer high_severity_tickets_30d;
        public Decimal avg_ticket_resolution_hrs;
        public Decimal csat_score;
    }

    public class BatchRequestPayload {
        public List<AccountFeaturesPayload> accounts;
    }

    public class RiskDriverDTO {
        public String feature;
        public String label;
        public Decimal impact_pct;
        public String impact_label;
        public String description;
    }

    public class PredictionDTO {
        public String account_id;
        public String account_name;
        public Decimal arr_usd;
        public Decimal churn_risk_score;
        public String churn_risk_tier;
        public Decimal expansion_propensity;
        public List<RiskDriverDTO> top_risk_drivers;
        public String top_risk_drivers_text;
        public String recommended_action;
        public String model_version;
        public Decimal latency_ms;
    }

    public class BatchResponseDTO {
        public List<PredictionDTO> predictions;
        public String model_version;
        public Decimal latency_ms;
    }

    /**
     * Scores a single Account synchronously (used by the LWC "Re-Score with AI" action)
     * and persists updated risk & expansion fields.
     */
    public static PredictionDTO scoreAndSyncSingleAccount(Id accountId) {
        List<Account> records = [
            SELECT
                Id,
                Name,
                Industry,
                AnnualRevenue,
                Type,
                NumberOfEmployees,
                Churn_Risk_Score__c,
                Churn_Risk_Tier__c,
                Expansion_Propensity__c,
                Top_Risk_Drivers__c,
                Recommended_Action__c,
                Last_AI_Scored_At__c
            FROM Account
            WHERE Id = :accountId
            WITH USER_MODE
            LIMIT 1
        ];
        if (records.isEmpty()) {
            throw new ChurnScoringException('Account not found or inaccessible: ' + accountId);
        }

        Account acc = records[0];
        AccountFeaturesPayload payload = buildPayloadFromAccount(acc);

        HttpRequest req = new HttpRequest();
        req.setEndpoint(NAMED_CREDENTIAL_PREFIX + '/predict');
        req.setMethod('POST');
        req.setHeader('Content-Type', 'application/json');
        req.setTimeout(TIMEOUT_MS);
        req.setBody(JSON.serialize(payload));

        Http http = new Http();
        HttpResponse res = http.send(req);
        if (res.getStatusCode() < 200 || res.getStatusCode() >= 300) {
            throw new ChurnScoringException(
                'ML API returned HTTP ' + res.getStatusCode() + ': ' + res.getBody()
            );
        }

        PredictionDTO prediction = (PredictionDTO) JSON.deserialize(res.getBody(), PredictionDTO.class);
        applyPredictionsToAccounts(new List<Account>{ acc }, new Map<Id, PredictionDTO>{ acc.Id => prediction });
        return prediction;
    }

    /**
     * Bulk-scores up to 200 Accounts in a single HTTP callout for nightly batch jobs.
     */
    public static Integer scoreAndSyncAccounts(List<Account> accounts) {
        if (accounts == null || accounts.isEmpty()) {
            return 0;
        }

        List<AccountFeaturesPayload> payloads = new List<AccountFeaturesPayload>();
        for (Account acc : accounts) {
            payloads.add(buildPayloadFromAccount(acc));
        }

        BatchRequestPayload batchReq = new BatchRequestPayload();
        batchReq.accounts = payloads;

        HttpRequest req = new HttpRequest();
        req.setEndpoint(NAMED_CREDENTIAL_PREFIX + '/predict/batch');
        req.setMethod('POST');
        req.setHeader('Content-Type', 'application/json');
        req.setTimeout(TIMEOUT_MS);
        req.setBody(JSON.serialize(batchReq));

        Http http = new Http();
        HttpResponse res = http.send(req);
        if (res.getStatusCode() < 200 || res.getStatusCode() >= 300) {
            throw new ChurnScoringException(
                'Batch ML API returned HTTP ' + res.getStatusCode() + ': ' + res.getBody()
            );
        }

        BatchResponseDTO batchRes = (BatchResponseDTO) JSON.deserialize(res.getBody(), BatchResponseDTO.class);
        Map<Id, PredictionDTO> byId = new Map<Id, PredictionDTO>();
        if (batchRes != null && batchRes.predictions != null) {
            for (PredictionDTO pred : batchRes.predictions) {
                if (String.isNotBlank(pred.account_id)) {
                    byId.put((Id) pred.account_id, pred);
                }
            }
        }

        return applyPredictionsToAccounts(accounts, byId);
    }

    @TestVisible
    private static AccountFeaturesPayload buildPayloadFromAccount(Account acc) {
        AccountFeaturesPayload p = new AccountFeaturesPayload();
        p.account_id = acc.Id;
        p.account_name = acc.Name;

        // Map standard Salesforce fields cleanly to ML contract with safe defaults
        Decimal arr = acc.AnnualRevenue != null && acc.AnnualRevenue > 0 ? acc.AnnualRevenue : 48000;
        p.arr_usd = arr;
        p.segment = arr >= 100000 ? 'Enterprise' : (arr >= 35000 ? 'Mid-Market' : 'SMB');
        p.industry = mapIndustry(acc.Industry);

        Integer vehicles = acc.NumberOfEmployees != null && acc.NumberOfEmployees > 0
            ? Math.max(10, Math.min(600, acc.NumberOfEmployees))
            : 60;
        p.contracted_vehicles = vehicles;
        p.tenure_months = 18;
        p.days_to_renewal = 60;
        p.billing_overdue_days = 0;
        p.nps_score = 20;
        p.qbr_completed_last_90d = 1;
        p.exec_sponsor_engaged = 1;
        p.active_vehicles_30d = Integer.valueOf(Math.round(vehicles * 0.80));
        p.avg_daily_logins_30d = 20.0;
        p.prior_30d_logins = 22.0;
        p.safety_alerts_per_vehicle = 1.9;
        p.eld_compliance_rate = 93.0;
        p.api_integration_active = 1;
        p.feature_adoption_score = 70.0;
        p.support_tickets_30d = 2;
        p.high_severity_tickets_30d = 0;
        p.avg_ticket_resolution_hrs = 14.0;
        p.csat_score = 4.2;
        return p;
    }

    private static String mapIndustry(String sfIndustry) {
        if (String.isBlank(sfIndustry)) {
            return 'Logistics';
        }
        String lower = sfIndustry.toLowerCase();
        if (lower.contains('construction')) return 'Construction';
        if (lower.contains('energy') || lower.contains('utilities')) return 'Energy';
        if (lower.contains('retail') || lower.contains('wholesale') || lower.contains('manufacturing')) {
            return 'Distribution';
        }
        if (lower.contains('service')) return 'Field Services';
        return 'Logistics';
    }

    private static Integer applyPredictionsToAccounts(
        List<Account> accounts,
        Map<Id, PredictionDTO> predictionsById
    ) {
        List<Account> updates = new List<Account>();
        Datetime nowTs = Datetime.now();

        for (Account acc : accounts) {
            PredictionDTO pred = predictionsById.get(acc.Id);
            if (pred == null) {
                continue;
            }
            Account upd = new Account(Id = acc.Id);
            upd.Churn_Risk_Score__c = pred.churn_risk_score;
            upd.Churn_Risk_Tier__c = pred.churn_risk_tier;
            upd.Expansion_Propensity__c = pred.expansion_propensity;
            upd.Top_Risk_Drivers__c = pred.top_risk_drivers_text;
            upd.Recommended_Action__c = pred.recommended_action != null && pred.recommended_action.length() > 255
                ? pred.recommended_action.substring(0, 255)
                : pred.recommended_action;
            upd.Last_AI_Scored_At__c = nowTs;
            updates.add(upd);
        }

        if (updates.isEmpty()) {
            return 0;
        }

        SObjectAccessDecision decision = Security.stripInaccessible(AccessType.UPDATABLE, updates);
        List<Database.SaveResult> results = Database.update(decision.getRecords(), false);
        Integer successCount = 0;
        for (Database.SaveResult sr : results) {
            if (sr.isSuccess()) {
                successCount++;
            }
        }
        return successCount;
    }
}
