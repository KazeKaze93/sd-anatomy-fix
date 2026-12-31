/** What is laid over the picture on show. A variant is the result and is judged clean: paint and lines over it
 * hide its faults. The marks come back with a tool in hand, on the Image and on the Draft. */
export const isResult = (which: string): boolean => which.startsWith('variant-')

export const marksShown = (which: string, hidden: boolean): boolean =>
  !hidden && !isResult(which) && which !== 'levels' && which !== 'guide'
