package com.secs.se363.controller;

import com.secs.se363.dto.HitlApiDtos.HitlReviewRequest;
import com.secs.se363.dto.HitlApiDtos.HitlReviewResponse;
import com.secs.se363.service.PredictionHitlService;
import jakarta.validation.Valid;
import java.util.List;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/v1/reviews")
public class HitlReviewController {

    private final PredictionHitlService service;

    public HitlReviewController(PredictionHitlService service) {
        this.service = service;
    }

    @GetMapping
    public List<HitlReviewResponse> listAll() {
        return service.listAllReviews();
    }

    @PutMapping("/{reviewId}")
    public HitlReviewResponse update(
        @PathVariable Long reviewId,
        @Valid @RequestBody HitlReviewRequest request
    ) {
        return service.updateReview(reviewId, request);
    }
}
