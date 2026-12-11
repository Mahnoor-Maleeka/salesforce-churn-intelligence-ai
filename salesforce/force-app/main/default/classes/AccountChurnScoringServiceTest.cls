@IsTest
private class AccountChurnScoringServiceTest {
    private class MockChurnApiSuccess implements HttpCalloutMock {
        public HttpResponse respond(HttpRequest req) {
            HttpResponse res = new HttpResponse();
            res.setHeader('Content-Type', 'application/json');
            res.setStatusCode(200);

            if (req.getEndpoint().endsWith('/predict/batch')) {
                List<Account> accs = [SELECT Id, Name FROM Account LIMIT 10];
                List<Map<String, Object>> preds = new List<Map<String, Object>>();
                for (Account a : accs) {
                    preds.add(new Map<String, Object>{
                        'account_id' => a.Id,
                        'account_name' => a.Name,
                        'arr_usd' => 84000,
                        'churn_risk_score' => 82.4,
                        'churn_risk_tier' => 'Critical',
                        'expansion_propensity' => 14.2,
                        'top_risk_drivers_text' => '- Fleet utilization at 42% vs 84% benchmark (+19.4% risk)',
                        'recommended_action' => 'Immediate Executive Save Play: Trigger VP QBR within 48h.'
                    });
                }
                res.setBody(JSON.serialize(new Map<String, Object>{
                    'predictions' => preds,
                    'model_version' => '1.0.0',
                    'latency_ms' => 12.5
                }));
            } else {
                Account a = [SELECT Id, Name FROM Account LIMIT 1];
                res.setBody(JSON.serialize(new Map<String, Object>{
                    'account_id' => a.Id,
                    'account_name' => a.Name,
                    'arr_usd' => 84000,
                    'churn_risk_score' => 82.4,
                    'churn_risk_tier' => 'Critical',
                    'expansion_propensity' => 14.2,
                    'top_risk_drivers_text' => '- Fleet utilization at 42% vs 84% benchmark (+19.4% risk)',
                    'recommended_action' => 'Immediate Executive Save Play: Trigger VP QBR within 48h.'
                }));
            }
            return res;
        }
    }

    private class MockChurnApiFailure implements HttpCalloutMock {
        public HttpResponse respond(HttpRequest req) {
            HttpResponse res = new HttpResponse();
            res.setStatusCode(503);
            res.setBody('{"detail":"Model warming up"}');
            return res;
        }
    }

    @TestSetup
    static void setupData() {
        Account acc = new Account(
            Name = 'Frontier Logistics Co',
            Industry = 'Transportation',
            AnnualRevenue = 84000,
            NumberOfEmployees = 95
        );
        insert acc;
    }

    @IsTest
    static void testSingleAccountRescoreAndController() {
        Account acc = [SELECT Id FROM Account LIMIT 1];
        Test.setMock(HttpCalloutMock.class, new MockChurnApiSuccess());

        Test.startTest();
        AccountRiskController.AccountRiskSnapshot snap = AccountRiskController.rescoreAccount(acc.Id);
        Test.stopTest();

        System.assertEquals(82.4, snap.churnRiskScore);
        System.assertEquals('Critical', snap.churnRiskTier);
        System.assertEquals(14.2, snap.expansionPropensity);
        System.assertNotEquals(null, snap.lastScoredAt);
    }

    @IsTest
    static void testBatchScorerExecution() {
        Test.setMock(HttpCalloutMock.class, new MockChurnApiSuccess());

        Test.startTest();
        Database.executeBatch(new AccountChurnBatchScorer(), 50);
        Test.stopTest();

        Account updated = [
            SELECT Churn_Risk_Score__c, Churn_Risk_Tier__c
            FROM Account
            LIMIT 1
        ];
        System.assertEquals(82.4, updated.Churn_Risk_Score__c);
        System.assertEquals('Critical', updated.Churn_Risk_Tier__c);
    }

    @IsTest
    static void testApiErrorThrowsException() {
        Account acc = [SELECT Id FROM Account LIMIT 1];
        Test.setMock(HttpCalloutMock.class, new MockChurnApiFailure());

        Boolean threw = false;
        Test.startTest();
        try {
            AccountChurnScoringService.scoreAndSyncSingleAccount(acc.Id);
        } catch (AccountChurnScoringService.ChurnScoringException ex) {
            threw = true;
        }
        Test.stopTest();

        System.assert(threw, 'Expected ChurnScoringException on HTTP 503');
    }
}
