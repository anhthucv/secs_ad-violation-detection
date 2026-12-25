package com.secs.se363.model;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.FetchType;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.ManyToOne;
import jakarta.persistence.PrePersist;
import jakarta.persistence.PreUpdate;
import jakarta.persistence.Table;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;

@Entity
@Table(name = "hitl_reviews")
public class HitlReviewEntity {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "prediction_event_id", nullable = false)
    private PredictionEventEntity predictionEvent;

    @Column(name = "post_id", nullable = false, length = 128)
    private String postId;

    @Column(name = "claim_id", length = 64)
    private String claimId;

    @Enumerated(EnumType.STRING)
    @Column(name = "decision_label", nullable = false, length = 64)
    private HitlEnums.HitlDecisionLabel decisionLabel;

    @Column(name = "regulation_reference", length = 512)
    private String regulationReference;

    @Column(name = "reviewer_note", columnDefinition = "TEXT")
    private String reviewerNote;

    @Column(name = "reviewer_id", nullable = false, length = 128)
    private String reviewerId;

    @Column(name = "created_at", nullable = false, updatable = false)
    private OffsetDateTime createdAt;

    @Column(name = "updated_at", nullable = false)
    private OffsetDateTime updatedAt;

    @PrePersist
    public void onCreate() {
        OffsetDateTime now = OffsetDateTime.now(ZoneOffset.UTC);
        if (this.createdAt == null) {
            this.createdAt = now;
        }
        this.updatedAt = now;
    }

    @PreUpdate
    public void onUpdate() {
        this.updatedAt = OffsetDateTime.now(ZoneOffset.UTC);
    }

    public Long getId() { return id; }
    public PredictionEventEntity getPredictionEvent() { return predictionEvent; }
    public void setPredictionEvent(PredictionEventEntity predictionEvent) { this.predictionEvent = predictionEvent; }
    public String getPostId() { return postId; }
    public void setPostId(String postId) { this.postId = postId; }
    public String getClaimId() { return claimId; }
    public void setClaimId(String claimId) { this.claimId = claimId; }
    public HitlEnums.HitlDecisionLabel getDecisionLabel() { return decisionLabel; }
    public void setDecisionLabel(HitlEnums.HitlDecisionLabel decisionLabel) { this.decisionLabel = decisionLabel; }
    public String getRegulationReference() { return regulationReference; }
    public void setRegulationReference(String regulationReference) { this.regulationReference = regulationReference; }
    public String getReviewerNote() { return reviewerNote; }
    public void setReviewerNote(String reviewerNote) { this.reviewerNote = reviewerNote; }
    public String getReviewerId() { return reviewerId; }
    public void setReviewerId(String reviewerId) { this.reviewerId = reviewerId; }
    public OffsetDateTime getCreatedAt() { return createdAt; }
    public OffsetDateTime getUpdatedAt() { return updatedAt; }
}
