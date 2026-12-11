import { LightningElement, api, wire } from 'lwc';
import { ShowToastEvent } from 'lightning/platformShowToastEvent';
import { refreshApex } from '@salesforce/apex';
import getAccountRisk from '@salesforce/apex/AccountRiskController.getAccountRisk';
import rescoreAccount from '@salesforce/apex/AccountRiskController.rescoreAccount';

export default class AccountRiskCard extends LightningElement {
    @api recordId;
    riskData;
    wiredResult;
    isLoading = false;

    @wire(getAccountRisk, { accountId: '$recordId' })
    wiredRisk(result) {
        this.wiredResult = result;
        if (result.data) {
            this.riskData = result.data;
        } else if (result.error) {
            this.showToast('Error loading AI Risk Card', this.reduceError(result.error), 'error');
        }
    }

    get hasScore() {
        return this.riskData && this.riskData.churnRiskScore !== null && this.riskData.churnRiskScore !== undefined;
    }

    get formattedChurnScore() {
        return this.hasScore ? Number(this.riskData.churnRiskScore).toFixed(1) : '0.0';
    }

    get formattedExpansionScore() {
        const val = this.riskData?.expansionPropensity;
        return val !== null && val !== undefined ? Number(val).toFixed(1) : '0.0';
    }

    get riskTier() {
        return this.riskData?.churnRiskTier || 'Low';
    }

    get tierBadgeClass() {
        const tier = this.riskTier;
        return `tier-pill tier-${tier}`;
    }

    get churnBarStyle() {
        const score = Math.min(100, Math.max(0, Number(this.riskData?.churnRiskScore || 0)));
        const colors = {
            Critical: '#ba0517',
            High: '#dd7a01',
            Medium: '#ca8a04',
            Low: '#2e844a'
        };
        const bg = colors[this.riskTier] || '#0176d3';
        return `width: ${score}%; background-color: ${bg};`;
    }

    get expansionBarStyle() {
        const score = Math.min(100, Math.max(0, Number(this.riskData?.expansionPropensity || 0)));
        return `width: ${score}%;`;
    }

    get driverLines() {
        const raw = this.riskData?.topRiskDrivers;
        if (!raw) return [];
        return raw
            .split('\n')
            .map((line) => line.replace(/^-\s*/, '').trim())
            .filter(Boolean)
            .map((text, idx) => ({ id: `drv-${idx}`, text }));
    }

    get recommendedAction() {
        return this.riskData?.recommendedAction || '';
    }

    get lastScoredAt() {
        return this.riskData?.lastScoredAt || null;
    }

    async handleRescore() {
        this.isLoading = true;
        try {
            const updated = await rescoreAccount({ accountId: this.recordId });
            this.riskData = updated;
            await refreshApex(this.wiredResult);
            this.showToast(
                'AI Score Updated',
                `Churn Risk: ${Number(updated.churnRiskScore).toFixed(1)}% (${updated.churnRiskTier})`,
                'success'
            );
        } catch (error) {
            this.showToast('AI Re-Score Failed', this.reduceError(error), 'error');
        } finally {
            this.isLoading = false;
        }
    }

    showToast(title, message, variant) {
        this.dispatchEvent(new ShowToastEvent({ title, message, variant }));
    }

    reduceError(error) {
        return error?.body?.message || error?.message || 'Unexpected error';
    }
}
