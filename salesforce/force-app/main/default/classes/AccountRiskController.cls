/**
 * Lightning Web Component controller exposing stored Account AI risk metrics
 * and synchronous single-account re-scoring.
 */
public with sharing class AccountRiskController {
    public class AccountRiskSnapshot {
        @AuraEnabled public Id accountId;
        @AuraEnabled public String accountName;
        @AuraEnabled public Decimal churnRiskScore;
        @AuraEnabled public String churnRiskTier;
        @AuraEnabled public Decimal expansionPropensity;
        @AuraEnabled public String topRiskDrivers;
        @AuraEnabled public String recommendedAction;
        @AuraEnabled public Datetime lastScoredAt;
    }

    @AuraEnabled(cacheable=true)
    public static AccountRiskSnapshot getAccountRisk(Id accountId) {
        List<Account> accounts = [
            SELECT
                Id,
                Name,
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
        if (accounts.isEmpty()) {
            throw new AuraHandledException('Account not found or inaccessible.');
        }
        Account acc = accounts[0];
        AccountRiskSnapshot snap = new AccountRiskSnapshot();
        snap.accountId = acc.Id;
        snap.accountName = acc.Name;
        snap.churnRiskScore = acc.Churn_Risk_Score__c;
        snap.churnRiskTier = acc.Churn_Risk_Tier__c;
        snap.expansionPropensity = acc.Expansion_Propensity__c;
        snap.topRiskDrivers = acc.Top_Risk_Drivers__c;
        snap.recommendedAction = acc.Recommended_Action__c;
        snap.lastScoredAt = acc.Last_AI_Scored_At__c;
        return snap;
    }

    @AuraEnabled
    public static AccountRiskSnapshot rescoreAccount(Id accountId) {
        try {
            AccountChurnScoringService.scoreAndSyncSingleAccount(accountId);
            return getAccountRisk(accountId);
        } catch (Exception ex) {
            throw new AuraHandledException(ex.getMessage());
        }
    }
}
