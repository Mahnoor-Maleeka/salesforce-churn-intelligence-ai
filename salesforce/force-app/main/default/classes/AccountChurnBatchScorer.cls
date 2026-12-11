/**
 * Nightly Schedulable + Batchable job that scores active customer Accounts in chunks of 50
 * to stay well within Salesforce callout timeout and heap limits.
 */
public with sharing class AccountChurnBatchScorer implements Database.Batchable<SObject>, Database.AllowsCallouts, Schedulable {
    private static final Integer BATCH_SIZE = 50;

    public Database.QueryLocator start(Database.BatchableContext bc) {
        return Database.getQueryLocator([
            SELECT Id, Name, Industry, AnnualRevenue, Type, NumberOfEmployees
            FROM Account
            WHERE AnnualRevenue != null
            WITH USER_MODE
        ]);
    }

    public void execute(Database.BatchableContext bc, List<Account> scope) {
        AccountChurnScoringService.scoreAndSyncAccounts(scope);
    }

    public void finish(Database.BatchableContext bc) {
        // Optional hook for telemetry or admin summary logging
    }

    public void execute(SchedulableContext sc) {
        Database.executeBatch(new AccountChurnBatchScorer(), BATCH_SIZE);
    }
}
