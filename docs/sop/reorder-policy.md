# Reorder Policy (SYNTHETIC)

## When to raise a purchase requisition
Raise a purchase requisition when on-hand stock falls to or below the reorder point. Reorder point = average daily demand x supplier lead time + safety stock.

## Order quantity
Order enough to cover demand for the lead time plus 30 days, rounded up to the supplier's minimum order quantity. Subtract any open purchase orders already in transit for the same SKU and warehouse.

## Approval
Requisitions under Rs 5 lakh are approved by the warehouse manager. Above Rs 5 lakh, the regional procurement head approves.
