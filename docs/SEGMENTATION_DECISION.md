# Listing Segmentation Decision

## Context

The original academic baseline trained one regression model across all values of the `Nature` column.

The segment analysis shows that the dataset combines several economically different prediction problems, including long-term rental, property sale, land, commercial properties, vacation rental, and shared accommodation.

## Segment summary

| Nature          | Listings | Median Price |
| --------------- | -------: | -----------: |
| Rental          |    9,338 |    1,200 TND |
| Sale            |    8,966 |  420,000 TND |
| Land            |    4,779 |  300,000 TND |
| Offices & Shops |    1,860 |    3,500 TND |
| Vacation rental |      356 |      615 TND |
| Sharing         |       16 |      340 TND |
| Purchase        |        2 |  125,000 TND |

## Decision

The next version will not train a single model across every listing category.

### Rental model

The first prediction problem will use listings where:

```text
Nature == "Rental"
```

This model will estimate long-term rental listing prices.

### Residential sale model

The second prediction problem will initially use listings where:

```text
Nature == "Sale"
```

Property types will be inspected before training so land, commercial properties, and incompatible categories can be excluded from the residential-sale cohort.

### Future independent models

The following segments may later receive independent models:

* Land
* Commercial properties

They will not be mixed with residential rental or sale data.

### Excluded from the current iteration

The following categories will be excluded:

* Vacation rental
* Sharing
* Purchase

Vacation rental represents a different pricing process and currently contains only 356 observations. Sharing and Purchase do not contain enough observations for reliable independent modeling.

## Outlier strategy

Outliers will be analyzed and treated separately for each selected segment.

A global price-cleaning threshold is inappropriate because rental, sale, land, and commercial listings have fundamentally different price scales.

The project will report:

* Record counts before and after cleaning
* Price quantiles by segment
* Surface quantiles by segment
* Rules used to remove or cap invalid values
* The effect of cleaning on the target distribution

## Current conclusion

The original combined model is retained only as a historical academic baseline.

All future model performance will be measured separately for clearly defined market segments.
